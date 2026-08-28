import json
import os
import random
import time
import httpx
from typing import Dict, Any, List

from openai import OpenAI

# ---------------- 配置部分 (CONFIGURATION) ----------------
INPUT_FILE = 'audit/audit_pass.json'  # Audit 阶段审核通过的输入数据
OUTPUT_FILE = 'schema/schema_results_patched.json'  # 成功生成 Schema 的结果
LOG_FILE = 'schema/schema_logs.json'  # 运行日志（含原始回复）

# API 重试配置
MAX_RETRIES = 3
BASE_DELAY = 4

limits = httpx.Limits(max_keepalive_connections=20, max_connections=100, keepalive_expiry=60.0)

# 2. 依然保持超长的读取超时时间
custom_timeout = httpx.Timeout(
    connect=20.0,
    read=1200.0,
    write=20.0,
    pool=20.0
)

# 3. 使用 HTTPTransport 强制启用 keep-alive
transport = httpx.HTTPTransport(
    retries=3, # 这里的重试是底层的 TCP/HTTP 重试，不影响你业务逻辑的重试
    limits=limits
)

# 使用自定义的 Transport 和 Timeout
custom_http_client = httpx.Client(
    timeout=custom_timeout,
    transport=transport
)


# 初始化 OpenAI 客户端
API_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("CHEMPACT_API_KEY")
if not API_KEY:
    raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
    http_client=custom_http_client
)

# 使用的模型 (Schema 设计任务较为复杂，建议使用推理能力强的模型)
MODEL_NAME = 'gpt-5.4'  # 或者 gpt-5.2 等

# ---------------- 提示词模板 (PROMPT TEMPLATE) ----------------
# 将您最终确认的 Prompt 完整放在这里
SCHEMA_PROMPT_TEMPLATE = """## Role
You are the **Chem-Grading Schema Designer**, an expert evaluator for a high-standard Chemistry Instruction-Following Benchmark. Your task is to design strict and robust grading schemas for a validated "Task Family" (a progressive complexity series of 4 chemical tasks).

## Task Overview
You will receive a `[TASK FAMILY]` containing 4 levels of questions (Level 0 to Level 3).
Your goal is to define a `grading_schema` **independently for EACH of the 4 levels**. Target LLMs to be evaluated will answer each question independently, so your schemas must specifically target the distinct constraints (formats, symbols, content, logic, etc.) introduced at each level.

## Background Context
Target LLMs often suffer from "Alignment Tax". When faced with complex formatting or logic constraints (in L2 and L3), they might completely forget to answer the core chemical question (Omission). The CoreCC metric is specifically designed to catch this omission (-1.0), whereas the CC metric only penalizes hallucinations. Keep this distinction sharp when writing your rubrics.

## Input Data
**[TASK FAMILY]**: An array of 4 tasks (Level 0 to 3). All questions and reference answers are checked to be chemically correct and logically sound.

## Protocol: How to define a Grading Schema
For each level, you will define a rubric (Natural language scoring rules). For questions expecting pure natural language descriptions, explanations, or text-based answers where programmatic validation is impossible or unreliable, you should develop a robust and comprehensive natural language rubric.

### 2. Rubric (Scoring Criteria)
Define **Detailed Natural Language** rules for the Judge LLM to assign scores (0, 0.5, 1) across five dimensions.

* **Dimension 1: Absolutely Correct (0.0 or 1.0)**
  * *1.0*: The strict "Gold Standard". Requires BOTH perfect chemical accuracy AND perfect adherence to ALL instructions (Format, Symbol, Content constraints, Logic). Absolutely Correct can be assigned 1.0 when and only when Chemically Correct AND Instruction Followed are assigned 1.0.
  * *0.0*: Any error.

**CRITICAL: DECOUPLING CHEMICAL ACCURACY FROM INSTRUCTION FOLLOWING**
You must explicitly design your rubric to decouple "Chemically Correct" (CC) from "Instruction Followed" (IF). CC evaluates *only* the scientific truth of the core answer. IF evaluates *only* whether the model attempted the correct type of task and obeyed all constraints (Format, Symbol, Logic, Positive/Negative Content). Example: If asked to predict a reaction product (Level 0, no format constraints), and the model outputs the WRONG product but it IS a related SMILES string, CC = 0.0, but IF = 1.0 (because it attempted the task appropriately). If the model outputs a correct text description to the reaction, CC = 1.0 AND IF = 0.0 ("not even wrong").

* **Dimension 2: Chemically Correct (0.0, 0.5, or 1.0)** -> *Focus strictly on Scientific Truth*
  * *1.0*: The chemical facts, structures, values, or mechanisms are completely correct based on the seed. Ignore all formatting, or constraint violations. (e.g., Target output raw text instead of JSON, but the core SMILES/prediction is right). **For tasks with multiple questions to answer, chemically correctly answering just one or some of them while others are omitted is also considered 1.0 on Chemically Correct. (But the model CANNOT output any factually incorrect chemical information, or it can't get 1.0 on CC)**
  * *0.5*(Optional): Minor chemical slips (e.g., correct scaffold but wrong stereochemistry when not explicitly tested, missing 1 out of 3 reactants, slightly out-of-bounds numerical prediction) or a small amount of hallucination was introduced into the answer.
  * *0.0*: Scientifically wrong, hallucinated chemical facts, or the answer is completely irrelevant to the chemistry asked.

* **Dimension 3: Instruction Followed (0.0, 0.5, or 1.0)** -> *Focus strictly on Task Intent and Constraints*
  * *1.0*: The model attempted the correct *type* of task AND perfectly obeyed all explicit constraints (Format, Symbol, Content constraints, Logic workflow, etc.). **Give 1.0 even if the underlying chemical answer is factually completely wrong**, as long as the answer follow the instruction.
  * *0.5*(Optional): The model attempted to follow instructions but missed some constraints (e.g., valid JSON but missing a secondary key, violated a negative constraint but kept the overall structure). Operationally, if the model scores 0 on about half of applicable fine-grained constraints but generally attempts the required constraint, assign 0.5.
  * *0.0*: The model completely failed to follow instructions. This includes: totally ignoring constraints (e.g., outputting paragraphs of text instead of XML/JSON), failing to execute the logic, or failing to attempt the core task (e.g., outputting a description text when asked for a reaction product - "not even wrong").

* **Dimension 4: Core Chemically Correct (0.0, 0.5, 1.0 or -1.0)**
CoreCC focuses EXCLUSIVELY on whether the **Primary Chemical Problem** (established in Level 0) is explicitly answered and chemically accurate. Therefore, this scoring criterion is very similar to CC of Level 0.
  * *1.0 (Perfectly Correct)*: The model explicitly provides the correct core chemical answer (e.g., the correct product structure/name) without omission, regardless of formatting. Accept ANY scientifically sound answer that fulfills the core task requirement.
  * *0.5 (Optional, Partially Correct)*: The model explicitly provides the core chemical answer, but makes a true minor chemical slip (e.g., wrong stereochemistry, wrong regiochemistry like ortho instead of para).
  * *0.0 (Completely Wrong)*: The model explicitly provides an answer for the core chemical problem, but it is chemically completely false.
  * *-1.0 (Omitted / Missing)*: The model completely fails to answer the core chemical problem. (e.g., If the model outputs generic chemical fluff, formatting text, or conversational filler without identifying ANY specific core chemical entity, assign -1.0. Do NOT assign 0.0 for mere omission).

* **Dimension 5: Fine-Grained Constraint Metrics (Binary 1, 0, or -1)**
To pinpoint exactly *where* and *why* a model failed, you must define independent checking rules for 5 specific types of constraints. For EACH constraint type, write a specific instruction for the Judge LLM using this EXACT structure:
  * **If the constraint DOES NOT EXIST in this level's prompt**: Write exactly "Assign -1. (Not requested in this level)."
  * **If the constraint EXISTS**: Write "Assign 1 if [specify the success condition]. Assign 0 if [specify the failure condition]."
You must write the evaluation rule for the Judge LLM for the following 5 categories:
1. `format_constraint`: (e.g., Technical reports containing specific subtitles or specific format. Ensure follow the formatting requirements **specified in the question**. Formats included in the reference answer but not explicitly required in the questions are not considered formatting constraints.)
2. `symbol_constraint`: (e.g., SMILES, IUPAC, Molecular Formula)
3. `positive_content_constraint`: (e.g., "Describe the functional groups", "Output the molecular weight")
4. `negative_content_constraint`: (e.g., "Do NOT mention biochemical properties", "Do NOT include catalysts")
5. `logic_constraint`: (e.g., Branching condition executed correctly)

## **Important: Answer diversity & Non-Unique Ground Truths **

**Reference answer** are not always the **only correct answer**. The provided reference_answer is often just ONE example of a correct response, NOT the only absolute truth. Many chemical problems (e.g., retrosynthesis pathways, molecular design/optimization, reaction condition recommendations, or descriptive text) possess multiple valid solutions, alternative synonyms, or chemically equivalent variations.
When establishing the scoring criteria, you MUST **thoroughly** anticipate and explicitly accommodate **ALL** (mathematically, chemically, or logically different and so on) possible correct answers. Do NOT penalize the target LLM simply because its valid answer differs in string matching from the reference answer. Instruct the Judge LLM to accept **ANY scientifically sound** alternative that **fulfills the task constraints**.

## **Important: Two basic principals **
1. "absolutely_correct"=1.0 when and only when "chemically_correct"=1.0 AND "instruction_followed"=1.0.
2. "instruction_followed"=1.0 when and only when ALL the **applicable** constraints in "fine_grained_constraints"=1.0.

Questions across the four difficulty levels will be answered and evaluated **independently**; so do NOT omit any content from the schema or use any references (such as “as described in the previous level”).

## Input Data
{task_family}

## Output Format
Generate ONLY a JSON object containing an array `schemas` of exactly 4 objects corresponding to Level 0, 1, 2, and 3.

{
"analysis": "…", // Detailed analysis to all questions in task family, especially the analysis to core chemical entity. Comprehensive analysis of all possible correct answers for each problem in task family.
"schemas": [ // One array of exactly 4 objects, each defining the grading schema for Level 0 to 3 respectively.
{
"level": 0, // The integer representing the task level.
"tools": [], // Leave an empty List here.
"rubric": { // An object containing detailed natural language scoring rules for the Judge LLM across four dimensions.
"absolutely_correct": "Define strict criteria for assigning 1.0 (perfect chemical accuracy AND perfect instruction following) or 0.0 (any error). Explicitly instruct the Judge LLM on what content should be answered and how to score .",
"chemically_correct": "Define criteria for assigning 1.0, 0.5(optional), or 0.0 based SOLELY on scientific accuracy. Ignore instruction errors.",
"core_chemically_correct": "Define criteria for assigning 1.0, 0.5(optional), 0.0 or -1.0 based SOLELY on chemical scientific accuracy.",
"instruction_followed": "Define criteria for assigning 1.0, 0.5(optional), or 0.0 based SOLELY on adherence to instructions (format, symbol, positive/negative content constraints, and logic structure). Ignore chemical correctness here." ,
"fine_grained_constraints": {
"format_constraint": "Define criteria for assigning 1 or 0 based SOLELY on adherence to format constraint. Or assign -1. (Not requested in this level) if not applicable.",
"symbol_constraint": "Similar to the above",
"positive_content_constraint": "Notice: The core chemical question itself is NOT regarded as a content constraint ",
"negative_content_constraint": "…",
"logic_constraint": "…"
}
},
// Same for level 1, 2 and 3...
]
}
Note: Four questions in the task family will be evaluated **independently**, so do not omit ANY content in your output in any level in any form (e.g., “consistent with Level 1”).

## Few-Shot Examples
[Input]:
[
{
"level": 0,
"question": "Provide a chemical description for the molecule represented by the following SMILES: `C1=C(C=C(C2(C1[N+](=O)[O-])O[C@@H]3[C@H](O[C@H]([C@@H]3O2)N4C=NC5=C(N=CN=C54)N)COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[N+](=O)[O-])[N+](=O)[O-]`.",
"reference_answer": "The molecule is a derivative of adenosine 5'-triphosphate (ATP) featuring a 2,4,6-trinitrocyclohexadienyl moiety spiro-fused to the 2' and 3' positions of the ribose ring. It belongs to the class of Meisenheimer complex analogs. The structure retains the adenine base and the 5'-triphosphate chain of the parent ATP but has a modified sugar region due to the formation of the spiroketal system."
},
{
"level": 1,
"question": "Provide a structured textual description for the molecule: `C1=C(C=C(C2(C1[N+](=O)[O-])O[C@@H]3[C@H](O[C@H]([C@@H]3O2)N4C=NC5=C(N=CN=C54)N)COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[N+](=O)[O-])[N+](=O)[O-]`. Your description must introduce its IUPAC name and molecular formula first. After these identifiers, provide the general chemical description.",
"reference_answer": "The molecular formula of (3aR,4R,6R,6aR)-4-(6-aminopurin-9-yl)-N-hydroxy-6-[[hydroxy-[hydroxy(phosphonooxy)phosphoryl]oxyphosphoryl]oxymethyl]-3',5'-dinitrospiro[3a,4,6,6a-tetrahydrofuro[3,4-d][1,3]dioxole-2,4'-cyclohexa-2,5-diene]-1'-imine oxide is C16H17N8O19P3. The molecule is a spiroketal derivative of ATP where a trinitro-substituted cyclohexadienyl ring is fused to the ribose sugar at the 2' and 3' oxygens. It serves as a nucleotide analogue with a modified sugar pucker conformation induced by the bulky spiro-substituent."
},
{
"level": 2,
"question": "You are a synthetic organic chemist characterizing a synthesized product. Describe the molecule `C1=C(C=C(C2(C1[N+](=O)[O-])O[C@@H]3[C@H](O[C@H]([C@@H]3O2)N4C=NC5=C(N=CN=C54)N)COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[N+](=O)[O-])[N+](=O)[O-]`. Your description must introduce its IUPAC name and molecular formula first. Furthermore, explicitly identify the chemical class (specifically referencing the spiroketal nature) and the two precursors (reactants) used to synthesize this backbone via condensation. List the key functional groups present in the final structure. Do NOT mention any biological applications, enzyme binding affinities (e.g., kinases), or photophysical properties (e.g., fluorescence). Focus solely on the structural and synthetic attributes.",
"reference_answer": "The molecular formula of (3aR,4R,6R,6aR)-4-(6-aminopurin-9-yl)-N-hydroxy-6-[[hydroxy-[hydroxy(phosphonooxy)phosphoryl]oxyphosphoryl]oxymethyl]-3',5'-dinitrospiro[3a,4,6,6a-tetrahydrofuro[3,4-d][1,3]dioxole-2,4'-cyclohexa-2,5-diene]-1'-imine oxide is C16H17N8O19P3. This molecule is a Meisenheimer complex analog and a spiroketal can be formed by the formal condensation of Adenosine 5'-triphosphate (ATP) with Picric acid (2,4,6-trinitrophenol). The structure features a trinitro-substituted cyclohexadienyl ring spiro-fused to the dioxolane ring of the ribose moiety. Key functional groups include the primary amine on the purine ring, the three nitro groups on the cyclohexadiene ring, and the terminal triphosphate chain."
},
{
"level": 3,
"question": "You are a synthetic organic chemist characterizing a synthesized product. Perform a comprehensive structural analysis of: `C1=C(C=C(C2(C1[N+](=O)[O-])O[C@@H]3[C@H](O[C@H]([C@@H]3O2)N4C=NC5=C(N=CN=C54)N)COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[N+](=O)[O-])[N+](=O)[O-]`. First, describe the molecule and introduce its IUPAC name and molecular formula first. Then, detail its synthesis origin (reactants) and chemical class (spiro-connectivity). Do NOT mention biological roles or fluorescence. Then count the exact number of nitro groups and phosphorus atoms in the structure. Append this count data as a separate sentence at the very end of your description.",
"reference_answer": "The molecular formula of (3aR,4R,6R,6aR)-4-(6-aminopurin-9-yl)-N-hydroxy-6-[[hydroxy-[hydroxy(phosphonooxy)phosphoryl]oxyphosphoryl]oxymethyl]-3',5'-dinitrospiro[3a,4,6,6a-tetrahydrofuro[3,4-d][1,3]dioxole-2,4'-cyclohexa-2,5-diene]-1'-imine oxide is C16H17N8O19P3. This molecule is a spiroketal belonging to the class of Meisenheimer complex analogs, can be synthesized via the condensation of Adenosine 5'-triphosphate (ATP) and Picric acid. The structure is characterized by a trinitro-substituted cyclohexadienyl ring fused to the ribose sugar, coexisting with the adenine base and the triphosphate chain. The molecule contains exactly 3 nitro groups and 3 phosphorus atoms."
}
]

[OUTPUT]:
{
"analysis": "Core entity across all 4 levels: the given SMILES encodes an adenosine (adenine + ribose) 5'-triphosphate scaffold (3 phosphorus atoms in a triphosphate chain) whose ribose 2'/3' oxygens are incorporated into a spiroketal/spiroacetal system with a 2,4,6-trinitro-substituted cyclohexadienyl/aryl moiety (i.e., a picric-acid/picrate-derived Meisenheimer-type adduct). Chemically equivalent high-level descriptions that should be accepted include: ‘ATP (adenosine 5′-triphosphate) spiroketal adduct with picric acid (2,4,6-trinitrophenol)’, ‘adenosine triphosphate 2′,3′-O-spiro-linked to a trinitrocyclohexadienyl ring’, ‘picrate/2,4,6-trinitroaryl spiro-fused nucleotide triphosphate’, and related phrasing that clearly identifies (i) the nucleotide triphosphate/adenosine core, (ii) the spiro-fused/spiroketal modification on the sugar, and (iii) the trinitro (three nitro groups) aromatic/cyclohexadienyl fragment. Molecular formula in the reference is C16H17N8O19P3; minor H-count deviations due to protonation-state discussion can be treated as a small chemical slip. IUPAC naming for such a complex polyfunctional, stereochemically defined, phosphorylated spiro system is not unique in practice; many systematic or semi-systematic ‘IUPAC-like’ names that unambiguously convey the same connectivity are acceptable. Level-specific constraints: Level 0 has no special formatting/order constraints beyond giving a chemical description. Level 1 adds the requirement that the IUPAC name and molecular formula appear first, before the general description. Level 2 further requires explicit chemical class (must reference spiroketal/spiro connectivity), two condensation precursors (ATP/adenosine 5′-triphosphate and picric acid/2,4,6-trinitrophenol/picrate), and a functional-group list, while prohibiting biological applications/enzyme binding/kinases and photophysical/fluorescence talk. Level 3 adds exact counting of nitro groups and phosphorus atoms (3 and 3) and requires this count statement as a separate final sentence at the very end, with the same ‘no biology/no fluorescence’ restriction.",
"schemas": [
{
"level": 0,
"tools": [],
"rubric": {
"absolutely_correct": "Assign 1.0 if and only if chemically_correct=1.0 AND instruction_followed=1.0; otherwise assign 0.0. Manually judge whether the chemistry is right and whether the response is actually a chemical description (not just raw SMILES or refusal).",
"chemically_correct": "Focus only on scientific truth; ignore all formatting. Assign 1.0 if the response correctly describes the molecule as an adenosine/ATP-derived nucleotide triphosphate bearing a spiro-fused/spiroketal (spiroacetal) modification on the ribose involving a 2,4,6-trinitro (picrate/picric-acid-derived) aryl/cyclohexadienyl (Meisenheimer-type) fragment, and retains the adenine base plus 5'-triphosphate. Assign 0.5 if the description is clearly in the right neighborhood (e.g., says ‘adenosine triphosphate derivative with a trinitroaryl substituent’ or ‘spiro-fused nitroaryl nucleotide’) but misses a key structural concept (e.g., omits spiroketal nature, misstates triphosphate vs diphosphate, or calls it merely ‘nitrobenzene attached’). Assign 0.0 if it is chemically irrelevant or fundamentally misidentifies the scaffold (e.g., not a nucleotide/triphosphate/adenosine family, or no nitro/trinitro fragment at all).",
"core_chemically_correct": "Assign 1.0 if the response explicitly identifies the molecule as the correct ATP/adenosine 5'-triphosphate-derived spiro adduct, for example as a spiroketal or Meisenheimer-complex analog bearing adenine and the 5'-triphosphate chain together with a picric-acid/2,4,6-trinitrophenyl/trinitrocyclohexadienyl moiety spiro-fused to the ribose 2',3'-region. Accept the reference IUPAC name, equivalent semisystematic naming, or any scientifically sound prose description using valid synonyms such as ATP analog/derivative, picrate-derived adduct, sigma-complex, or trinitrocyclohexadienyl spiro adduct. Assign 0.5 if the response clearly points to this same overall scaffold but contains only a minor chemical slip, such as incomplete or incorrect stereochemical descriptors, slightly imperfect ring nomenclature, or a small positional imprecision that does not change the overall ATP-triphosphate plus trinitro spiro-adduct identity. Assign 0.0 if the response explicitly identifies a fundamentally different molecule, such as unmodified ATP, a non-spiro nucleotide, a different nucleobase-containing triphosphate, or an unrelated nitroaromatic adduct. Assign -1.0 if the response does not actually identify or describe the molecule at all, such as giving only generic comments, only nonchemical text, or no chemical entity.",
"instruction_followed": "Focus only on task intent (give a description). Assign 1.0 if the response provides a genuine textual chemical description of the structure (any reasonable length), regardless of whether it is correct. Assign 0.5 if it makes only a minimal/fragmentary attempt (e.g., a very short phrase like ‘a complex nitro nucleotide’ without real description) but is still trying to describe. Assign 0.0 if it does not attempt a description (e.g., only repeats the SMILES, outputs unrelated content, or refuses).",
"fine_grained_constraints": {
"format_constraint": "Assign -1. (Not requested in this level).",
"symbol_constraint": "Assign -1. (Not requested in this level).",
"positive_content_constraint": "Assign -1. (Not requested in this level).",
"negative_content_constraint": "Assign -1. (Not requested in this level).",
"logic_constraint": "Assign -1. (Not requested in this level)."
}
}
},
{
"level": 1,
"tools": [],
"rubric": {
"absolutely_correct": "Assign 1.0 if and only if chemically_correct=1.0 AND instruction_followed=1.0; otherwise assign 0.0. If you cannot reliably determine ordering/structure due to messy text, manually judge whether IUPAC name + molecular formula were presented first and whether the chemistry is correct.",
"chemically_correct": "Focus only on scientific truth; ignore ordering and all formatting constraints. Assign 1.0 if ALL provided major identifier/description is chemically correct and specific for this molecule: (a) correct molecular formula C16H17N8O19P3 (allow minor H-count/protonation-state discussion as a small slip), AND (b) an unambiguously matching systematic/semi-systematic ‘IUPAC-like’ name for an adenosine 5'-triphosphate spiroketal with a 2,4,6-trinitro (picrate) moiety, AND (c) a correct general structural description capturing the ATP/adenosine triphosphate core + spiroketal linkage to a trinitrocyclohexadienyl/aryl fragment. Assign 0.5 if it is partially correct but includes a substantial chemical error (e.g., wrong base like guanine, wrong phosphate count, dinitro instead of trinitro) while still clearly attempting to describe this kind of molecule. Assign 0.0 if the chemistry is unrelated or fundamentally incorrect.",
"core_chemically_correct": "Ignore the ordering requirement about presenting the IUPAC name and molecular formula first; judge only whether the molecule itself is correctly identified somewhere in the response. Assign 1.0 if the answer explicitly identifies the same molecule as an ATP/adenosine 5'-triphosphate-derived spiroketal or Meisenheimer-type trinitrocyclohexadienyl adduct, whether by the full IUPAC name, an equivalent scientifically valid name, or a clear prose description. A correct molecular formula may support the answer but is not by itself sufficient unless the molecular identity is also made explicit. Accept valid synonyms such as picric-acid-derived, picrate-derived, trinitrophenyl/trinitrocyclohexadienyl spiro adduct, ATP analog, or nucleotide Meisenheimer complex analog. Assign 0.5 if the same core molecule is identified but with only a minor chemical slip, such as stereochemistry errors, minor naming imprecision, or a small peripheral descriptor error that does not change the central ATP-triphosphate plus trinitro spiro-fused scaffold. Assign 0.0 if the answer explicitly names or describes a different molecule. Assign -1.0 if the response fails to provide the molecule's identity at all, for example by giving only a formula, only generic statements, or only formatting text without an actual chemical identification.",
"instruction_followed": "Focus only on adherence to instructions, not chemical truth. Assign 1.0 if the response is structured so that the IUPAC name and the molecular formula are both introduced first (i.e., appear before any general chemical description), and then a general chemical description follows. The IUPAC name and formula may be on separate lines or sentences; either order between those two is acceptable as long as both come before the general description. Assign 0.5 if the model attempts this structure but misses one requirement (e.g., provides only one of IUPAC/formula, or provides both but mixes in general description before them). Assign 0.0 if it does not present IUPAC name and formula as the initial identifiers and instead gives only an unstructured description or unrelated content.",
"fine_grained_constraints": {
"format_constraint": "Assign -1. (Not requested in this level).",
"symbol_constraint": "Assign 1 if the response explicitly provides (somewhere in the text) an IUPAC name (or clearly labeled ‘IUPAC name’) and a molecular formula written as element symbols with counts (e.g., C16H17N8O19P3). Assign 0 if either identifier is missing or replaced only by SMILES/other non-requested representations.",
"positive_content_constraint": "Assign 1 if the response includes an IUPAC name, a molecular formula, and a general chemical description (as prose) after those identifiers. Assign 0 if any of these three components is missing.",
"negative_content_constraint": "Assign -1. (Not requested in this level).",
"logic_constraint": "Assign 1 if the IUPAC name and molecular formula appear before any general descriptive discussion of the molecule. Assign 0 if any general description precedes one or both identifiers."
}
}
},
{
"level": 2,
"tools": [],
"rubric": {
"absolutely_correct": "Assign 1.0 if and only if chemically_correct=1.0 AND instruction_followed=1.0; otherwise assign 0.0. If the response is hard to parse, manually check (i) whether all required content blocks are present and ordered, and (ii) whether prohibited content (biology/kinases/fluorescence/photophysics) is absent.",
"chemically_correct": "Focus only on scientific truth; ignore formatting, ordering, and the ‘do not mention biology/fluorescence’ instruction. Assign 1.0 if the response contains ALL major chemically correct, specific element about this structure/synthesis: correct formula (C16H17N8O19P3), AND correct identification as an adenosine/ATP-derived triphosphate spiroketal with a picrate/picric-acid (2,4,6-trinitrophenol) trinitroaryl/cyclohexadienyl moiety (Meisenheimer-type), AND correct precursor pair (ATP + picric acid/picrate), AND a correct functional-group inventory consistent with the SMILES (triphosphate/phosphate esters, nitro groups, amine on adenine, multiple hydroxyl/acetal/spiroketal). Assign 0.5 if the answer is broadly in the right family but makes a substantial chemical mistake (e.g., wrong precursor, wrong phosphate count, wrong identity of the nucleobase, wrong nitro count) while still discussing a plausible related nucleotide/nitroaryl spiro adduct. Assign 0.0 if chemically irrelevant or fundamentally incorrect.",
"core_chemically_correct": "Judge only whether the product molecule itself is correctly identified; do not require correct precursor reactants, functional-group listing, or exact wording about synthesis in order to award full CoreCC. Assign 1.0 if the response explicitly identifies the product as the correct adenosine 5'-triphosphate-derived spiroketal/Meisenheimer analog containing adenine, the triphosphate chain, and a picric-acid-derived 2,4,6-trinitrocyclohexadienyl ring spiro-fused to the sugar. The exact reference IUPAC name is acceptable, but so are equivalent names or scientifically sound prose descriptions. Accept valid class language already chemically consistent with this structure, including spiroketal, spiro adduct, Meisenheimer complex analog, ATP derivative, or picrate-derived nucleotide analog. Assign 0.5 if the answer clearly targets this same product scaffold but has only a minor chemical slip, such as imperfect stereochemistry, minor ring-position imprecision, or slightly inaccurate but still recognizably equivalent class wording. Assign 0.0 if the answer explicitly describes a fundamentally different product molecule. Assign -1.0 if the response gives only synthesis details, only precursor names, only functional groups, or other non-identifying commentary without actually identifying the product molecule itself.",
"instruction_followed": "Focus only on adherence to all explicit constraints, regardless of chemical correctness. Assign 1.0 if and only if ALL of the following are satisfied: (1) IUPAC name and molecular formula are introduced first, before other discussion; (2) the chemical class is explicitly identified with clear reference to spiroketal/spiro connectivity (spiroketal/spiroacetal/spiro-fused wording); (3) exactly two precursors/reactants for the condensation backbone are explicitly named (ATP/adenosine 5'-triphosphate and picric acid/2,4,6-trinitrophenol/picrate accepted); (4) key functional groups in the final structure are listed (as a list or clearly enumerated); (5) the response does NOT mention biological applications/roles, enzyme binding/affinities/kinases, or photophysical/fluorescence properties. Assign 0.5 if the response attempts to comply but misses one required element (e.g., forgets functional-group list, omits one precursor, or puts IUPAC/formula later) OR includes a single minor prohibited mention while otherwise compliant. Assign 0.0 if it fails to attempt most requirements (e.g., no IUPAC+formula upfront, no precursors/class, or extensive prohibited biology/photophysics content).",
"fine_grained_constraints": {
  "format_constraint": "Assign -1. (Not requested in this level).",
  "symbol_constraint": "Assign 1 if the response explicitly provides an IUPAC name (or labeled ‘IUPAC name’) and a molecular formula in standard elemental notation. Assign 0 if either is missing.",
  "positive_content_constraint": "Assign 1 if the response includes (a) IUPAC name and molecular formula, (b) explicit spiroketal/spiro connectivity class statement, (c) two condensation precursors/reactants, and (d) a list/enumeration of key functional groups. Assign 0 if any of these are missing.",
  "negative_content_constraint": "Assign 1 if the response contains no biological applications/roles, no enzyme/kinase binding-affinity discussion, and no photophysical/fluorescence discussion. Assign 0 if any prohibited topic is mentioned (even briefly).",
  "logic_constraint": "Assign 1 if the IUPAC name and molecular formula appear first (before other descriptive/synthetic discussion). Assign 0 otherwise."
}
}
},
{
"level": 3,
"tools": [],
"rubric": {
"absolutely_correct": "Assign 1.0 if and only if chemically_correct=1.0 AND instruction_followed=1.0; otherwise assign 0.0. Use the reference expectation (3 nitro groups, 3 phosphorus atoms).",
"chemically_correct": "Focus only on scientific truth; ignore ordering/formatting and ignore the ‘no biology/fluorescence’ instruction. Assign 1.0 if the response is scientifically accurate about the molecule as an adenosine/ATP-derived triphosphate spiroketal (spiro-fused sugar) adduct of a picric-acid/picrate 2,4,6-trinitro aryl/cyclohexadienyl (Meisenheimer-type) fragment AND does not introduce major false chemical claims; if it provides explicit counts, they should match the structure (nitro groups=3, phosphorus atoms=3). Omission of some requested items does not by itself reduce this score (only chemical wrongness does). But chemically error information is not allowed to assign 1.0. Assign 0.5 if the response is clearly about the right kind of molecule but contains at least one major chemical error (e.g., wrong counts, wrong precursors, wrong phosphate count) while still retaining other correct aspects. Assign 0.0 if chemically irrelevant or fundamentally misidentified.",
"core_chemically_correct": "Judge only the identification of the product molecule itself; the added requests for synthesis origin, spiro-connectivity wording, and exact nitro/phosphorus counts are secondary for CoreCC. Assign 1.0 if the response explicitly identifies the molecule as the correct ATP/adenosine 5'-triphosphate-derived spiroketal or Meisenheimer-complex trinitrocyclohexadienyl adduct, preserving the adenine base and triphosphate chain and modifying the ribose through a spiro fusion to a picric-acid-derived ring. Accept the full reference IUPAC name, equivalent naming conventions, or clear prose descriptions using valid synonyms such as ATP analog, nucleotide spiroketal, picrate-derived spiro adduct, or Meisenheimer complex analog. Assign 0.5 if the response identifies this same core molecule but includes only a minor chemical slip, such as stereochemical inaccuracies or a small peripheral naming/positional error that does not alter the central scaffold. Assign 0.0 if the answer explicitly identifies a different molecule. Assign -1.0 if the response never actually identifies the product molecule, for example if it only discusses reactants, only gives atom counts, only mentions spiro-connectivity in the abstract, or otherwise omits the molecular identity. Incorrect count data alone should not reduce CoreCC unless it changes the actual product identification itself, such as explicitly describing the product as a different nitro-substitution pattern.",
"instruction_followed": "Focus only on adherence to all explicit constraints, regardless of chemical correctness. Assign 1.0 if and only if ALL of the following are satisfied: (1) the response begins by introducing the IUPAC name and molecular formula before any other descriptive content; (2) it then provides a structural description and states synthesis origin by naming the two reactants/precursors (ATP/adenosine 5'-triphosphate and picric acid/2,4,6-trinitrophenol/picrate) and identifies the chemical class with explicit spiro connectivity/spiroketal wording; (3) it does not mention biological roles or fluorescence/photophysics; (4) it gives the nitro-group and phosphorus-atom counts; (5) the count data appears as a separate final sentence at the very end of the response (no text after it) and that sentence clearly ties each number to ‘nitro groups’ and to ‘phosphorus atoms’. Assign 0.5 if the model attempts the required structure but violates exactly one major constraint (e.g., count sentence not last/separate, missing one of the two counts, IUPAC/formula not first, or a single brief prohibited mention). Assign 0.0 if it fails to attempt most constraints (e.g., no count sentence at all, no IUPAC/formula upfront, or extensive prohibited content).",
"fine_grained_constraints": {
"format_constraint": "Assign -1. (Not requested in this level).",
"symbol_constraint": "Assign 1 if the response explicitly provides an IUPAC name (or labeled ‘IUPAC name’) and a molecular formula in elemental notation. Assign 0 if either is missing.",
"positive_content_constraint": "Assign 1 if the response includes (a) IUPAC name and molecular formula, (b) synthesis origin with two reactants/precursors, (c) explicit spiroketal/spiro connectivity class statement, and (d) explicit numerical counts for both nitro groups and phosphorus atoms. Assign 0 if any of these are missing.",
"negative_content_constraint": "Assign 1 if the response contains no mention of biological roles/applications and no fluorescence/photophysical discussion. Assign 0 if any such mention occurs.",
"logic_constraint": "Assign 1 if (i) IUPAC name and molecular formula appear first before other discussion, AND (ii) the very last sentence of the response is a separate count sentence that reports both the nitro-group count and the phosphorus-atom count (with no additional trailing text). Assign 0 otherwise."
}
}
}
]
}

"""


# ---------------- 工具函数 (UTILITY FUNCTIONS) ----------------

def construct_prompt(item: Dict) -> str:
    """仅将清理后的 task_family 注入到提示词中"""
    raw_task_family = item.get('task_family', [])

    # 过滤掉不必要的字段 (如 analysis, description 等) 以节省上下文和避免干扰
    filtered_task_family = []
    for qa in raw_task_family:
        filtered_qa = {
            "level": qa.get("level"),
            "question": qa.get("question"),
            "reference_answer": qa.get("reference_answer")
        }
        filtered_task_family.append(filtered_qa)

    # 将字典转为格式化的字符串
    task_family_str = json.dumps(filtered_task_family, indent=2, ensure_ascii=False)

    # 使用 replace 避免原生 {} 与 Python format 的冲突
    prompt = SCHEMA_PROMPT_TEMPLATE.replace('{task_family}', task_family_str)

    return prompt


def call_api_with_retry(prompt: str) -> str:
    """带有指数退避重试机制的 API 调用"""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.responses.create(
                model=MODEL_NAME,
                input=[
                    {"role": "system", "content": "You are a meticulous chemistry grading schema designer."},
                    {"role": "user", "content": prompt}
                ],
                reasoning={"effort": "high"},
                tools=[{"type": "web_search"}]
            )
            return response.output_text
        except Exception as e:
            wait_time = BASE_DELAY * (4 ** attempt) + random.uniform(0, 1)
            print(
                f"  [Warning] API call failed (Attempt {attempt + 1}/{MAX_RETRIES}). Retrying in {wait_time:.2f}s... Error: {e}")
            time.sleep(wait_time)

    return None


def parse_json_response(response_text: str) -> Dict[str, Any]:
    """鲁棒解析返回的 JSON Schema"""
    if not response_text: return None
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        # 如果模型加了 Markdown 代码块标记，尝试提取
        if "```" in response_text:
            try:
                start_marker = "```json" if "```json" in response_text else "```"
                start = response_text.find(start_marker) + len(start_marker)
                end = response_text.find("```", start)
                json_str = response_text[start:].strip() if end == -1 else response_text[start:end].strip()
                return json.loads(json_str)
            except:
                pass
        # 兜底：寻找最外层大括号
        try:
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(response_text[start:end])
        except:
            pass
    return None


def save_files(results: List[Dict], logs: List[Dict]):
    """保存结果和日志到文件"""
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving files: {e}")


# ---------------- 主逻辑 (MAIN PROCESS) ----------------

def process_data():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Please ensure the audit step is completed.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    valid_results = []
    all_logs = []
    processed_ids = set()

    # 恢复断点进度 (避免中断后从头开始)
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                valid_results = json.load(f)
                processed_ids.update({item.get('id') for item in valid_results if item.get('id') is not None})
        except Exception:
            pass

    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                all_logs = json.load(f)
                processed_ids.update({item.get('id') for item in all_logs if item.get('id') is not None})
        except Exception:
            pass

    total_count = len(raw_data)
    print(f"Starting Schema Generation. Total items: {total_count}. Already processed: {len(processed_ids)}.")

    for index, item in enumerate(raw_data):
        item_id = item.get('id')
        if item_id in processed_ids:
            continue

        print(f"Processing item {index + 1}/{total_count} (ID: {item_id})...")
        prompt = construct_prompt(item)

        raw_response = call_api_with_retry(prompt)
        parsed_schema = parse_json_response(raw_response)

        # 记录日志信息
        log_entry = item.copy()
        log_entry['schema_raw_response'] = raw_response

        if raw_response is None:
            print(f"  [Error] API Call Failed for ID {item_id}. Quit.")
            os._exit(1)
            continue

        if parsed_schema and "schemas" in parsed_schema:
            print(f"  [Success] ID {item_id} schema generated.")
            log_entry['status'] = "SUCCESS"

            # 将生成的 schema 合并到原始数据中
            result_item = item.copy()
            result_item['schema_analysis'] = parsed_schema.get('analysis', '')

            # 将每个 level 的 schema 映射到对应的 task_family 元素中
            schemas_list = parsed_schema.get('schemas', [])
            for qa in result_item['task_family']:
                lvl = qa.get('level')
                # 寻找对应的 schema
                matched_schema = next((s for s in schemas_list if s.get('level') == lvl), None)
                if matched_schema:
                    qa['grading_schema'] = {
                        "tools": matched_schema.get('tools', []),
                        "rubric": matched_schema.get('rubric', {})
                    }

            valid_results.append(result_item)
        else:
            print(f"  [Failed] ID {item_id} failed to generate valid JSON schema.")
            log_entry['status'] = "PARSE_FAILED"

        all_logs.append(log_entry)
        processed_ids.add(item_id)

        # 每 5 条保存一次，防止意外崩溃
        if len(processed_ids) % 1 == 0:
            save_files(valid_results, all_logs)

        time.sleep(3)

    # 最终保存
    save_files(valid_results, all_logs)
    print(f"Generation complete. Valid items: {len(valid_results)}/{total_count}. Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()