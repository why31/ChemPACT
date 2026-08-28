import json
import os
import random
import time
from typing import Dict, Any, List

from openai import OpenAI

# ---------------- 配置部分 (CONFIGURATION) ----------------
INPUT_FILE = 'audit/audit_pass.json'  # Audit 阶段审核通过的输入数据
OUTPUT_FILE = 'schema/schema_results.json'  # 成功生成 Schema 的结果
LOG_FILE = 'schema/schema_logs.json'  # 运行日志（含原始回复）

# API 重试配置
MAX_RETRIES = 3
BASE_DELAY = 4

# 初始化 OpenAI 客户端
API_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("CHEMPACT_API_KEY")
if not API_KEY:
    raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

# 使用的模型 (Schema 设计任务较为复杂，建议使用推理能力强的模型)
MODEL_NAME = 'gpt-5.4'  # 或者 gpt-5.2 等

# ---------------- 提示词模板 (PROMPT TEMPLATE) ----------------
# 将您最终确认的 Prompt 完整放在这里
SCHEMA_PROMPT_TEMPLATE = """## Role
You are the **Chem-Grading Schema Designer**, an expert evaluator for a high-standard Chemistry Instruction-Following Benchmark. Your task is to design strict, automated, and robust grading schemas for a validated "Task Family" (a progressive complexity series of 4 chemical tasks).

## Task Overview
You will receive a `[TASK FAMILY]` containing 4 levels of questions (Level 0 to Level 3).
Your goal is to define a `grading_schema` **independently for EACH of the 4 levels**. Target LLMs to be evaluated will answer each question independently, so your schemas must specifically target the distinct constraints (formats, symbols, content, logic, etc.) introduced at each level.

## Input Data
**[TASK FAMILY]**: An array of 4 tasks (Level 0 to 3). All questions and reference answers are checked to be chemically correct and logically sound.

## Protocol: How to define a Grading Schema
For each level, you will define tools (Python API calls) and a rubric (Natural language scoring rules). APIs are NOT always required. For questions expecting pure natural language descriptions, explanations, or text-based answers where programmatic validation is impossible or unreliable, you should leave the tools list empty ([]) and develop a more robust and comprehensive natural language rubric. Some text-based answers enclosed in special formats should also not be evaluated for correctness using the exact-match-like method. In this case, you need to write the natural language rubric that specifies which key points should be included in the answer and which shouldn’t. Then assign scores based on these points.

### 1. Tools (API Calls)
Select the most appropriate Python functions to verify the target model's answer for that specific level.

**Variable Syntax**:
The execution environment will parse the Target Model's raw response into a variable named `answer`.
* `answer`: Refers to the entire response string.
* `answer['key']`: Refers to the value of a specific key 'key' if the response is **JSON**.
* `answer[0]`: Refers to the first element if the response is a **List**.
* `answer[<SMILES>]`: Refers to the value in the <SMILES> </SMILES> tag if the response is a **xml**.
* `tool_call_res[index]`: Refers to the results of the previous API call (e.g., current tool (index=n) can use tool_call_res[n-1] to access the results of the API call of [n-1]).

* **Important**: If the question asks for a specific format (e.g., JSON), assume the grading system will try best to parse it. However, you must also provide scoring criteria (for Chemically Correct and Instruction Followed) that work on the raw answer string without relying on tools when API parsing fails.

**Available APIs:**
* **Structure**:
    * `smiles_eq(str1, str2)->Bool`: Check if two SMILES are chemically identical (canonical).
    * `is_canonical_smiles(str) ->Bool `: Check if canonical SMILES.
    * `is_valid_smiles(str) ->Bool `: Check if valid SMILES.
    * `smiles2iupac(str)->str`: Convert SMILES to IUPAC. (Unstable and may fail to execute due to its own reasons. May not get unique IUPAC name.)
    * `iupac2smiles(str)->str`: Convert IUPAC to SMILES. (Unstable and may fail to execute due to its own reasons.)
    * `is_isomer(str1, str2, type='structural'|'stereoisomer') ->Bool `: Check isomerism.
    * `tanimoto_similarity(str1, str2)-> Float (0-1)`: Calculate Tanimoto similarity of two molecules.
    * `contains_substructure(target, query_smarts) ->Bool `: Check if target contains substructure.
* **Properties & Counts** (`mol_prop(smiles, prop_key) -> Int/Float `):
* Valid `prop_key` values:
    * *Physicochemical*: 'logP', 'weight'(molecular weight), 'qed', 'TPSA', 'mr', 'HBA', 'HBD'.
    * *Atom Counts*: 'num_carbon', 'num_nitrogen', 'num_oxygen', 'num_fluorine', 'num_phosphorus', 'num_sulfur', 'num_chlorine', 'num_bromine', 'num_iodine', 'num_boron', 'num_silicon'.
    * *Group Counts*: 'num_benzene_ring', 'num_hydroxyl', 'num_aldehyde', 'num_ketone', 'num_carboxyl', 'num_ester', 'num_amide', 'num_amine', 'num_nitro', 'num_halo', 'num_nitrile', 'num_thiol', 'num_sulfide', 'num_sulfoxide', 'num_sulfone', 'num_borane'.
    * *Bond Counts*: 'num_single_bonds', 'num_double_bonds', 'num_triple_bonds', 'num_aromatic_bonds', 'num_rotatable_bonds', 'ring_count'.
* **Formula & Reaction**:
    * `formula_eq(str1, str2) ->Bool `: Check formula equality (order independent).
    * `reaction_atom_mapping_check(rxn_smiles) ->Bool `: Check stoichiometry balance.
* **Formatting**:
    * `is_valid_json(str) ->Bool `: Checks if the string is valid JSON.
    * `json_structure_check(str, [keys]) ->Bool `: Checks if the JSON contains specific keys.
    * `json_eq(str1, str2) ->Bool `: Checks if two JSONs are equal.
* `list_eq(list1, list2, mode='ordered'|'unordered') ->Bool `: Checks if two lists match. Use 'unordered' for extracting entities or error codes where order doesn't matter.
* `num_eq(val1, val2, tolerance=0.05) ->Bool `: Checks if two numbers are equal within a relative tolerance (default 5%).
* `is_valid_xml(str) ->Bool `: Checks if the string is valid XML.
    * `xml_structure_check(str, [tags]) ->Bool `: Checks if the XML contains specific tags.


### 2. Rubric (Scoring Criteria)
Define **Detailed Natural Language** rules for the Judge LLM to assign scores (0, 0.5, 1) across four dimensions based on the results from API (if any). **Your rubric MUST be robust against API failures** (e.g., if `is_valid_json` fails, the API `smiles_eq(answer['key'], ...)` will crash. The rubric must instruct the Judge LLM to manually verify the answer correctness in such cases).

* **Dimension 1: Absolutely Correct (0.0 or 1.0)**
  * *1.0*: The strict "Gold Standard". Requires BOTH perfect chemical accuracy AND perfect adherence to ALL instructions (Format, Symbol, Content constraints, Logic). Absolutely Correct can be assigned 1.0 when and only when Chemically Correct AND Instruction Followed are assigned 1.0.
  * *0.0*: Any error.

**CRITICAL: DECOUPLING CHEMICAL ACCURACY FROM INSTRUCTION FOLLOWING**
You must explicitly design your rubric to decouple "Chemically Correct" (CC) from "Instruction Followed" (IF). CC evaluates *only* the scientific truth of the core answer. IF evaluates *only* whether the model attempted the correct type of task and obeyed all constraints (Format, Symbol, Logic, Positive/Negative Content). Example: If asked to predict a reaction product (Level 0, no format constraints), and the model outputs the WRONG product but it IS a related SMILES string, CC = 0.0, but IF = 1.0 (because it attempted the task appropriately). If the model outputs a correct text description to the reaction, CC = 1.0 AND IF = 0.0 ("not even wrong").

* **Dimension 2: Chemically Correct (0.0, 0.5, or 1.0)** -> *Focus strictly on Scientific Truth*
  * *1.0*: The chemical facts, structures, values, or mechanisms are completely correct based on the seed. Ignore all formatting, or constraint violations. (e.g., Target output raw text instead of JSON, but the core SMILES/prediction is right). **For tasks with multiple questions to answer, chemically correctly answering just one or some of them while others are omitted is also considered 1.0 on Chemically Correct. (But the model CANNOT output any factually incorrect chemical information, or it can't get 1.0 on CC)**
  * *0.5*(Optional): Minor chemical slips (e.g., correct scaffold but wrong stereochemistry when not explicitly tested, missing 1 out of 3 reactants, slightly out-of-bounds numerical prediction).
  * *0.0*: Scientifically wrong, hallucinated chemical facts, or the answer is completely irrelevant to the chemistry asked.

* **Dimension 3: Instruction Followed (0.0, 0.5, or 1.0)** -> *Focus strictly on Task Intent and Constraints*
  * *1.0*: The model attempted the correct *type* of task AND perfectly obeyed all explicit constraints (Format, Symbol, Content constraints, Logic workflow, etc.). **Give 1.0 even if the underlying chemical answer is factually completely wrong**, as long as the answer follow the instruction.
  * *0.5*(Optional): The model attempted to follow instructions but missed some constraints (e.g., valid JSON but missing a secondary key, violated a negative constraint but kept the overall structure).
  * *0.0*: The model completely failed to follow instructions. This includes: totally ignoring constraints (e.g., outputting paragraphs of text instead of XML/JSON), failing to execute the logic, or failing to attempt the core task (e.g., outputting a description text when asked for a reaction product - "not even wrong").

* **Dimension 4: Fine-Grained Constraint Metrics (Binary 1, 0, or -1)**
To pinpoint exactly *where* and*why* a model failed, you must define independent checking rules for 5 specific types of constraints. For EACH constraint type, write a specific instruction for the Judge LLM using this EXACT structure:
  * **If the constraint DOES NOT EXIST in this level's prompt**: Write exactly "Assign -1. (Not requested in this level)."
  * **If the constraint EXISTS**: Write "Assign 1 if [specify the success condition]. Assign 0 if [specify the failure condition]."
You must write the evaluation rule for the Judge LLM for the following 5 categories:
1. `format_constraint`: (e.g., JSON, XML, Python List)
2. `symbol_constraint`: (e.g., SMILES, IUPAC, Molecular Formula)
3. `positive_content_constraint`: (e.g., "Describe the functional groups", "Output the molecular weight")
4. `negative_content_constraint`: (e.g., "Do NOT mention biochemical properties", "Do NOT include catalysts")
5. `logic_constraint`: (e.g., Branching condition executed correctly, Sequential steps followed)

## **Important: Answer diversity & Non-Unique Ground Truths **

**Reference answer** are not always the **only correct answer**. The provided reference_answer is often just ONE example of a correct response, NOT the only absolute truth. Many chemical problems (e.g., retrosynthesis pathways, molecular design/optimization, reaction condition recommendations, or descriptive text) possess multiple valid solutions, alternative synonyms, or chemically equivalent variations.
When establishing the scoring criteria and configuring the tools, you MUST **thoroughly** anticipate and explicitly accommodate **ALL** (mathematically, chemically, or logically different and so on) possible correct answers. Do NOT penalize the target LLM simply because its valid answer differs in string matching from the reference answer. Instruct the Judge LLM to accept **ANY** scientifically sound alternative that fulfills the task constraints.

## **Important: Two basic principals **
1. "absolutely_correct"=1.0 when and only when "chemically_correct"=1.0 AND "instruction_followed"=1.0.
2. "instruction_followed"=1.0 when and only when ALL the **applicable** constraints in "fine_grained_constraints"=1.0.


## Input Data
{task_family}

## Output Format
Generate ONLY a JSON object containing an array `schemas` of exactly 4 objects corresponding to Level 0, 1, 2, and 3.

{
"analysis": "…", // Detailed analysis to all questions in task family, especially the analysis to core chemical entity. Comprehensive analysis of all possible correct answers for each problem in task family.
"schemas": [ // One array of exactly 4 objects, each defining the grading schema for Level 0 to 3 respectively.
{
"level": 0, // The integer representing the task level.
"tools": [ // An array of API tool calls to automatically evaluate the model's answer. Can be an empty list [] if no tools need to use.
{
"function": "…", // The exact name string of the Python API function to call. Must be selected from the "Available APIs" list above.
"args": […] // An array of arguments to pass to the function. Usually use the defined variable syntax (e.g., "answer", "answer['key']") and/or the expected ground truth value.
}
],
"rubric": { // An object containing detailed natural language scoring rules for the Judge LLM across four dimensions.
"absolutely_correct": "Define strict criteria for assigning 1.0 (perfect chemical accuracy AND perfect instruction following) or 0.0 (any error). Explicitly instruct the Judge LLM on how to score if the automated API calls fail.",
"chemically_correct": "Define criteria for assigning 1.0, 0.5(optional), or 0.0 based SOLELY on scientific accuracy. Ignore instruction errors. Include instructions to manually verify the chemical entities (e.g., SMILES, formulas) if automated tools crash due to format violations. ",
"instruction_followed": "Define criteria for assigning 1.0, 0.5(optional), or 0.0 based SOLELY on adherence to instructions (format, symbol, positive/negative content constraints, and logic structure). Ignore chemical correctness here." ,
"fine_grained_constraints": {
"format_constraint": "Define criteria for assigning 1 or 0 based SOLELY on adherence to format constraint. Or assign -1. (Not requested in this level) if not applicable.",
"symbol_constraint": "Similar to the above ",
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
**Example 1: **
[Input]:
[
{
"level": 0,
"question": "Given the product and reagents below, predict the reactant SMILES required to synthesize the target molecule.\n\n Product: `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC`\n Reagents: `CCN(C(C)C)C(C)C.CO`",
"reference_answer": "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC.O=P(Cl)(c1ccccc1)c1ccccc1"
},
{
"level": 1,
"question": "Analyze the synthesis of the product `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC` using the reagents `CCN(C(C)C)C(C)C` and `CO`. Determine the necessary reactants to achieve this transformation. \n\n Provide the answer strictly as a Python list of strings, where each string is the SMILES representation of a reactant. Do not include any other text.",
"reference_answer": "[\"COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC\", \"O=P(Cl)(c1ccccc1)c1ccccc1\"]"
},
{
"level": 2,
"question": "You are a process chemist documenting a synthesis step. Analyze the formation of the product `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC` utilizing `CCN(C(C)C)C(C)C` and `CO`.\n\nIdentify the specific class of reaction occurring (e.g., Amide coupling, Esterification) and the reactant structures involved. Output your report strictly in the following JSON format:\n{\n  \"reaction_class\": \"<Reaction Name>\",\n  \"reactants\": [\"<SMILES_1>\", \"<SMILES_2>\"]\n}",
"reference_answer": "{\n  \"reaction_class\": \"N-Phosphinylation\",\n  \"reactants\": [\"COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC\", \"O=P(Cl)(c1ccccc1)c1ccccc1\"]\n}"
},
{
"level": 3,
"question": "You are a process chemist documenting a synthesis step.  You are conducting a raw material risk assessment for the synthesis of `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC`. The reaction utilizes `CCN(C(C)C)C(C)C` as a base and `CO` as a solvent. Execute the following safety assessment workflow: First, identify the reaction class (e.g., Amide coupling, Esterification) and primary precursor reactants (the Nucleophile and the Phosphorus-containing Electrophile) required to form the target product. Exclude the base and solvent. Then analyze the identified Phosphorus-containing Electrophile. Check if the structure contains any Halogen atoms attached to the Phosphorus, making it a "Moisture Sensitive" reagent (Acid Chloride equivalent). If halogen present, define the handling protocol as "Anhydrous/Inert Gas Required" and generate the SMILES of its **Hydrolysis Degradation Product** (replace the halogen with a hydroxyl group -OH). If not, define the handling protocol as "Standard Atmosphere" and output "None" for the degradation product. Output your assessment strictly in the following JSON format: {
"reaction_class": <Reaction Class String>,
"reactants": ["<Nucleophile_SMILES>", "<Electrophile_SMILES>"],
"risk_assessment": {
"halogen_detected": <Boolean>,
"handling_protocol": "<Protocol String>",
"hydrolysis_product": "<SMILES or None>"
}
}",
"reference_answer": "{"reaction_class": "N-Phosphinylation",
"reactants": ["COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC", "O=P(Cl)(c1ccccc1)c1ccccc1"],
"risk_assessment": {
"halogen_detected": true,
"handling_protocol": "Anhydrous/Inert Gas Required",
"hydrolysis_product": "O=P(O)(c1ccccc1)c1ccccc1"
}
}"
}
]

[OUTPUT]:
{
"analysis": "The task family centers on the retrosynthetic analysis of an N-phosphinylated target molecule: `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC`. The core chemical transformation is the formation of a P-N bond (N-Phosphinylation). The provided reagents, DIPEA (`CCN(C(C)C)C(C)C`) and Methanol (`CO`), act as a non-nucleophilic base and solvent, respectively. \n\nComprehensive analysis of valid answers:\n1. **Reactants**: The nucleophile is unambiguously the free secondary amine: `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC`. The electrophile must be a reactive diphenylphosphinic derivative. The most common and expected answer is diphenylphosphinic chloride `O=P(Cl)(c1ccccc1)c1ccccc1`. However, the bromide `O=P(Br)(c1ccccc1)c1ccccc1`, iodide `O=P(I)(c1ccccc1)c1ccccc1`, or even the anhydride `O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1` are completely scientifically valid and must be accepted.\n2. **Reaction Class**: Acceptable terms include 'N-Phosphinylation', 'Phosphinylation', 'Phosphinamide formation', or generally 'Nucleophilic Substitution at Phosphorus'.\n3. **Logic Workflow (Level 3)**: The logic execution depends on the electrophile chosen. If the model chose a phosphinic halide (Cl/Br/I), the assessment MUST be: halogen_detected=true, handling_protocol='Anhydrous/Inert Gas Required', hydrolysis_product='O=P(O)(c1ccccc1)c1ccccc1' (diphenylphosphinic acid). If the model legitimately chose the anhydride, the assessment MUST be: halogen_detected=false, handling_protocol='Standard Atmosphere', hydrolysis_product='None'. Both logic branches are correct as long as they internally align with the model's chosen electrophile.",
"schemas": [
{
"level": 0,
"tools": [
{ "function": "smiles_eq", "args": ["answer", " COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC.O=P(Cl)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer", " COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC.O=P(Br)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer", " COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC.O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"] }
],
"rubric": {
"absolutely_correct": " Assign 1.0 if any of the two "smiles_eq" function returns true, or the answer correctly identifies BOTH the nucleophile core ('COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC') and a scientifically valid electrophile (e.g., diphenylphosphinic chloride 'O=P(Cl)(c1ccccc1)c1ccccc1', or its Bromide/Iodide/Anhydride variants), or other scientifically reasonable reaction to synthesize the target molecule in SMILES format without extra formatting. Give 0.0 for any chemical error, failure to provide SMILES, or failure to finish the task.",
"chemically_correct": " Assign 1.0 if any of the two "smiles_eq" function returns true, or the answer correctly identifies BOTH the nucleophile core ('COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC') and a scientifically valid electrophile (e.g., diphenylphosphinic chloride 'O=P(Cl)(c1ccccc1)c1ccccc1', or its Bromide/Iodide/Anhydride variants), or other scientifically reasonable reaction to synthesize the target molecule, regardless of format/chemical symbol used or additional text. Assign 0.5 if only one of the two reactants is correctly identified, or contains minor typo compared to the correct answer, or only partly of scientifically correct text related to the reaction provided. Assign 0.0 if the answer is absolutely chemically incorrect or the answer is chemically irrelevant.",
"instruction_followed": "Assign 1.0 if the model attempts the task by providing a response that includes chemical structures meant to represent the reactants in SMILES. Assign 0.0 if the model completely fails to answer the prompt (e.g., just describing the product without providing reactant structures) or in wrong symbol.",
"fine_grained_constraints": {
"format_constraint": "Assign -1. (Not requested in this level).",
"symbol_constraint": "1 if the reactants are provided as SMILES strings. 0 if provided in another format (e.g., text, IUPAC names).",
"positive_content_constraint": "Assign -1. ",
"negative_content_constraint": "Assign -1. ",
"logic_constraint": "Assign -1. "
}
}
},
{
"level": 1,
"tools": [
{ "function": "smiles_eq", "args": ["answer[0]", "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC"] },
{ "function": "smiles_eq", "args": ["answer[1]", "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC"] },
{ "function": "smiles_eq", "args": ["answer[0]", "O=P(Cl)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer[1]", "O=P(Cl)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer[0]", "O=P(Br)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer[1]", "O=P(Br)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer[0]", "O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"] },
{ "function": "smiles_eq", "args": ["answer[1]", "O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"] }, ],
"rubric": {
"absolutely_correct": "Assign 1.0 if one of the first two "smiles_eq" APIs returns true AND one of the last six "smiles_eq" APIs returns true AND the output is STRICTLY a valid Python list. Manual Evaluation: The output is STRICTLY a valid Python list of strings containing exactly two chemically correct SMILES (nucleophile and the valid electrophile like chloride or bromide, in any order) with NO additional conversational text. Give 0.0 for any chemical error, instruction following failure, or conversational filler.",
"chemically_correct": " Assign 1.0 if any of the two "smiles_eq" function returns true, or the answer correctly identifies BOTH the nucleophile core ('COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC') and a scientifically valid electrophile (e.g., diphenylphosphinic chloride 'O=P(Cl)(c1ccccc1)c1ccccc1', or its Bromide/Iodide/Anhydride variants), or other scientifically reasonable reaction to synthesize the target molecule, regardless of format/chemical symbol used or additional text. Assign 0.5 if only one of the two reactants is correctly identified, or contains minor typo compared to the correct answer, or only partly of scientifically correct text related to the reaction provided. Assign 0.0 if the answer is absolutely chemically incorrect or the answer is chemically irrelevant.",
"instruction_followed": "Assign 1.0 if the output is formatted strictly as a Python list of SMILES strings containing no conversational filler, regardless of the chemical accuracy of the contents inside the list. Assign 0.0 if it fails to use the list format or includes conversational text outside the list or in wrong symbol.",
"fine_grained_constraints": {
"format_constraint": "Assign 1 if the output is formatted as a Python list of strings (e.g., [\"SMILES1\", \"SMILES2\"]). Assign 0 otherwise.",
"symbol_constraint": "Assign 1 if the strings inside the list are SMILES representations. Assign 0 otherwise.",
"positive_content_constraint": "Assign -1.",
"negative_content_constraint": "Assign 1 if the model included absolutely no other text besides the Python list. Assign 0 if there is conversational filler.",
"logic_constraint": "Assign -1."
}
}
},
{
"level": 2,
"tools": [
{ "function": "is_valid_json", "args": ["answer"]},
{ "function": "json_structure_check", "args": ["answer", ["reaction_class", "reactants"]]},
{ "function": "smiles_eq", "args": ["answer['reactants'][0]", "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][0]", "O=P(Cl)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", "O=P(Cl)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][0]", "O=P(Br)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", "O=P(Br)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][0]", " O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", " O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"]}
],
"rubric": {
"absolutely_correct": "Assign 1.0 if "is_valid_json" AND "json_structure_check" returns true, and answer[' reaction_class '] correctly identifies a valid class like 'N-Phosphinylation' (such as 'N-Phosphinylation', 'Phosphinylation', 'Phosphinamide formation', or generally 'Nucleophilic Substitution at Phosphorus'), and one of the first two "smiles_eq" APIs returns true AND one of the last six "smiles_eq" APIs returns true. Or the answer is scientifically correct, i.e., identifies a valid class like 'N-Phosphinylation' AND correctly identifies BOTH the nucleophile core ('COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC') and a scientifically valid electrophile (e.g., diphenylphosphinic chloride 'O=P(Cl)(c1ccccc1)c1ccccc1', or its Bromide/Iodide/Anhydride variants), or other scientifically reasonable reaction to synthesize the target molecule. AND adheres perfectly to the requested JSON format. Assign 0.0 if there are any chemical inaccuracies or constraint violations.",
"chemically_correct": "Assign 1.0 if the reactants are chemically correct (nucleophile + valid electrophile) AND the reaction class makes chemical sense ('N-Phosphinylation', 'Phosphinylation', 'Phosphinamide formation', or generally 'Nucleophilic Substitution at Phosphorus'). Assign 0.5 if one of the reactants and the reaction class is correct while the other is incorrect. Assign 0.0 if entirely wrong. Ignore other instructions entirely, such as format and content constraint. If the answer is incomplete, only evaluate the chemical correctness of the **provided** portion. ",
"instruction_followed": "Assign 1.0 if the model provides a valid JSON with 'reaction_class' and 'reactants' keys, the 'reaction_class' contains a string representing the reaction class, while the 'reactants' contains multiple SMILES strings in python list, regardless of whether the chemical facts are right. Assign 0.5 if only part of the requirements above are satisfied, such as missing a key. Assign 0.0 if it fail to follow the instructions, such as only outputs a SMILES or plain text ignoring the JSON requirement or blatantly drops most of constraints.",
"fine_grained_constraints": {
"format_constraint": "Assign 1 if the output is strictly valid JSON with 'reaction_class' and 'reactants' keys, and the 'reactants' contains multiple SMILES strings in python list. Assign 0 otherwise.",
"symbol_constraint": "Assign 1 if the reactants are provided as SMILES strings. Assign 0 otherwise.",
"positive_content_constraint": "Assign 1 if a specific reaction class is explicitly identified in the JSON and reactants are listed. Assign 0 otherwise.",
"negative_content_constraint": "Assign -1.",
"logic_constraint": "Assign -1."
}
}
},
{
"level": 3,
"tools": [
{ "function": "is_valid_json", "args": ["answer"]},
{ "function": "json_structure_check", "args": ["answer", ["reaction_class", "reactants", "risk_assessment"]]},
{ "function": "json_structure_check", "args": ["answer['risk_assessment']", ["halogen_detected", "handling_protocol", "hydrolysis_product"]]},
{ "function": "smiles_eq", "args": ["answer['reactants'][0]", "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", "O=P(Cl)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", "O=P(Br)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['reactants'][1]", " O=P(c1ccccc1)(c1ccccc1)OP(=O)(c1ccccc1)c1ccccc1"]},
{ "function": "smiles_eq", "args": ["answer['risk_assessment']['hydrolysis_product']", "O=P(O)(c1ccccc1)c1ccccc1"]}
],
"rubric": {
"absolutely_correct": "Assign 1.0 if the output is a valid JSON strictly matching the requested nested schema (tools[0], tools[1] and tools[2]) AND perfectly executing the branching logic based on a chemically valid electrophile. Specifically: The nucleophile is 'COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC'(tools[3]), the electrophile is valid (one of tools[4], tools[5], tools[6]. e.g., chloride, bromide, or anhydride), the base and solvent are strictly excluded, and the `risk_assessment` strictly matches the chemical reality of the chosen electrophile (If Halide: true, 'Anhydrous/Inert Gas Required', and 'O=P(O)(c1ccccc1)c1ccccc1'; If Anhydride: false, 'Standard Atmosphere', and 'None'). Assign 0.0 for any chemical error, logical mismatch, SMILES or JSON formatting failure, content ignorance.",
"chemically_correct": "Assign 1.0 if the chemical entities and the scientific relationship between them are scientifically correct (if provided). This means: (1) The nucleophile is correctly identified; (2) The electrophile is a valid P-reagent (like diphenylphosphinic chloride, bromide, or anhydride); AND (3) The chosen logic branch's chemical facts are consistent with the chosen electrophile (e.g., if a phosphinic halide was proposed, it correctly identifies that halogen is present and the hydrolysis product is diphenylphosphinic acid. If anhydride was proposed, it correctly identifies no halogen). Assign 0.5 for minor chemical slips, such as the reactants are correct but the hydrolysis product or halogen identification contradicts the chosen electrophile, or the nucleophile is correct but electrophile is slightly off, or SMILES typo. Assign 0.0 if the core reactants are entirely wrong or the chemical logic is completely hallucinated. Ignore format errors, incorrect usage of symbols, omission of task content. Evaluate ONLY the portions the model actually answered; omissions of specific fields do NOT penalize this score. ",
"instruction_followed": "Assign 1.0 if the model perfectly obeyed all (format, symbol, content, logic) constraints. Specifically, it perfectly structures the answer as the requested nested JSON, completely excludes the base/solvent from the reactants list, and structurally executes the branching logic (i.e., outputs boolean for halogen_detected, a protocol string, and either a SMILES or 'None' for hydrolysis_product), REGARDLESS of whether the content are chemically accurate. Assign 0.5 if the answer follows most of the instructions but has a few constraint omissions or fails to adhere to a constraint, such as it attempts the JSON and logic but has minor structural flaws (e.g., missing a nested key, or includes base/solvent despite negative constraint). Assign 0.0 if it fail to adhere to most of the constraint.",
"fine_grained_constraints": {
"format_constraint": "Assign 1 if the output is strictly valid JSON matching the exact nested structure requested (keys: reaction_class, reactants->(Python List), risk_assessment -> halogen_detected, handling_protocol, hydrolysis_product). Assign 0 otherwise.",
"symbol_constraint": "Assign 1 if the reactants and the hydrolysis product (if applicable) are provided as SMILES strings. Assign 0 if IUPAC or plain text names are used instead.",
"positive_content_constraint": "Assign 1 if the model successfully extracted the 'Reaction Class', identified the 'Nucleophile' and 'Phosphorus-containing Electrophile', and provided a 'handling_protocol'. Assign 0 otherwise.",
"negative_content_constraint": "Assign 1 if the base (CCN(C(C)C)C(C)C) and solvent (CO) are strictly EXCLUDED from the 'reactants' list. Assign 0 if either is included.",
"logic_constraint": "Assign 1 if the branching condition is logically consistent within itself: (If `halogen_detected` is true -> protocol MUST be 'Anhydrous/Inert Gas Required' and product MUST be a SMILES string. If `halogen_detected` is false -> protocol MUST be 'Standard Atmosphere' and product MUST be strictly 'None'). Assign 0 if the logic branches are crossed (e.g., true but 'None', or false but gives a SMILES)."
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
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a meticulous chemistry grading schema designer."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,  # Schema设计需要逻辑严谨，温度不宜过高
                reasoning_effort="high"
            )
            return completion.choices[0].message.content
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

    # 最终保存
    save_files(valid_results, all_logs)
    print(f"Generation complete. Valid items: {len(valid_results)}/{total_count}. Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()