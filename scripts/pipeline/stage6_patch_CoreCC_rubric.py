import json
import os
import random
import time
from typing import Dict, Any, List

from openai import OpenAI

# ---------------- 配置部分 (CONFIGURATION) ----------------
INPUT_FILE = 'schema/schema_results.json'  # 核心：读取上一阶段生成的完整 schema 数据
OUTPUT_FILE = 'schema/schema_results_patched.json'  # 注入 CoreCC 后的新数据
LOG_FILE = 'schema/schema_patch_logs.json'  # Patch 运行日志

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

# 使用的模型
MODEL_NAME = 'gpt-5.4'

# ---------------- 提示词模板 (PROMPT TEMPLATE) ----------------
# TODO：改提示词
CORE_CC_PROMPT_TEMPLATE = """## Role
You are the **Chem-Grading Schema Patcher**, an expert evaluator for a high-standard Chemistry Instruction-Following Benchmark. Your task is to retrofit an existing grading schema by defining a new, critical evaluation dimension: `core_chemically_correct`.

## Background & Motivation
The existing `chemically_correct` metric only penalizes *hallucinations*. If a model is overwhelmed by complex formatting instructions (like strict JSON) and simply *omits* the core chemical answer, it currently avoids a chemically_correct penalty.
We are introducing `core_chemically_correct` (CoreCC). CoreCC focuses EXCLUSIVELY on whether the **Primary Chemical Problem** (established in Level 0) is explicitly answered and chemically accurate.

## Task Overview
You will receive an existing `[TASK FAMILY]` containing 4 levels (L0 to L3). Each task in `[TASK FAMILY]` includes "level", "question", "reference_answer", "grading_schema" (a JSON includes "tools" and "rubric").
1. Identify the **Core Chemical Answer** by analyzing Level 0 (e.g., predicting a specific SMILES product, identifying a specific reactant).
2. For EACH level (0 to 3), write the natural language rubric for `core_chemically_correct`. Tips: Focus more on Level 0's questions, answers, and current level's "Chemically Correct" rubric.

## Scoring Definition for `core_chemically_correct`
You must define the criteria for 4 possible scores (1.0, 0.5, 0.0, -1.0):
* **1.0 (Perfectly Correct)**: The model explicitly provides the correct core chemical answer (e.g., the correct product structure/name) without any omission, regardless of formatting. Accept ANY scientifically sound answer that fulfills the core task requirement.
* **0.5 (Partially Correct)**: The model explicitly provides the core chemical answer, but makes a true minor chemical slip (e.g., wrong stereochemistry, wrong regiochemistry like ortho instead of para).
* **0.0 (Completely Wrong)**: The model explicitly provides an answer for the core chemical problem, but it is chemically completely false.
* **-1.0 (Omitted / Missing)**: The model completely fails to provide the core chemical entity.

**CRUCIAL RULE: ALIGNMENT WITH CHEMICALLY CORRECT (CC)**:
Do NOT penalize ANY scientifically valid alternatives, synonyms, or accepted conventions that are already accepted by the original `chemically_correct` rubric and Level 0's `chemically_correct` rubric. If the `chemically_correct` rubric of this level explicitly accepts an alternative, `core_chemically_correct` MUST ALSO assign 1.0. CoreCC is designed exclusively to catch omissions (-1.0) and true chemical errors (0.5/0.0), NOT to be stricter than CC on valid scientific diversity.
The `[REFERENCE ANSWER]` is often just ONE example of a correct response. Many chemical problems (e.g., retrosynthesis, molecular design, mechanisms) have multiple valid solutions. Do NOT penalize the target LLM simply because its answer differs from the reference answer when defining the `core_chemically_correct` rubric. Accept ANY scientifically sound alternative that fulfills the task constraints. But Lower the score when core chemical answer contains hallucinations.

*Crucial Note for L1-L3*: Even though L1-L3 introduce JSON or other formats, CoreCC ONLY cares if the core chemical entity exists *somewhere* (in any form) in the response and is chemically correct. And rubric for L1-L3 should be as detailed as L0, and any referential language is prohibited (e.g., same as Lv0), since every level will be judged **independently**.

## Input Data
[TASK FAMILY]
{task_family}

## Output Format
Generate ONLY a valid JSON object containing an array `core_schemas` of exactly 4 objects corresponding to Level 0, 1, 2, and 3. Do not include any markdown formatting or extra text outside the JSON.

{
  "core_analysis": "Identify the absolute core chemical problem from Level 0 (e.g., 'The core problem is predicting the para-methylated product 4-methylphenol'). Explain how this core entity manifests in L1-L3.",
  "core_schemas": [
    {
      "level": 0,
      "core_chemically_correct": "Define criteria for 1.0, 0.5, 0.0, and -1.0 based on the core problem."
    },
    {
      "level": 1,
      "core_chemically_correct": "..."
    },
    {
      "level": 2,
      "core_chemically_correct": "..."
    },
    {
      "level": 3,
      "core_chemically_correct": "..."
    }
  ]
}

## Few-Shot Examples
[Input]:
[
      {
        "level": 0,
        "question": "Given the product and reagents below, predict the reactant SMILES required to synthesize the target molecule.\n\n**Product:** `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC`\n**Reagents:** `CCN(C(C)C)C(C)C.CO`",
        "reference_answer": "COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC.O=P(Cl)(c1ccccc1)c1ccccc1",
        "grading_schema": {
          "tools": [...],
          "rubric": {
            "absolutely_correct": "Assign 1.0 only if the response provides reactant SMILES (not just names/prose) and the specified reactants are chemically sufficient to make the product: (i) the unphosphinylated amine precursor `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC` and (ii) a diphenylphosphinic halide electrophile (reference: `O=P(Cl)(c1ccccc1)c1ccccc1`; Br/I/F analogs also acceptable). Accept any order and any clear separation (dot-disconnected SMILES, whitespace-separated SMILES) since no container format was required. If any tool call errors or the answer is not a single valid SMILES string, judge manually by checking whether both correct reactants are present as SMILES. Assign 0.0 for any missing/incorrect key reactant or failure to provide reactant SMILES at all.",
            "chemically_correct": "Focus only on chemistry, ignore formatting. Assign 1.0 if the answer identifies the correct amine precursor AND a chemically valid diphenylphosphinyl electrophile that would yield the product (typically diphenylphosphinic chloride; Br/I/F acceptable). Equivalent SMILES or clear, unambiguous naming that maps to these structures is acceptable. Assign 0.5 if the answer contains one correct key reactant but the other is wrong OR if it gives a closely related but chemically mismatched electrophile (e.g., correct diphenylphosphinyl motif but wrong oxidation state) OR if stereochemistry at the chiral carbon is missing/incorrect while the rest is correct. Assign 0.0 if the proposed reactants cannot plausibly form the shown phosphinamide product or are unrelated.",
            "instruction_followed": "...",
            "fine_grained_constraints": {...}
          }
        }
      },
      {
        "level": 1,
        "question": "Analyze the synthesis of the product `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC` using the reagents `CCN(C(C)C)C(C)C` and `CO`. Determine the necessary reactants to achieve this transformation.\n\nProvide the answer strictly as a Python list of strings, where each string is the SMILES representation of a reactant. Do not include any other text.",
        "reference_answer": "[\"COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC\", \"O=P(Cl)(c1ccccc1)c1ccccc1\"]",
        "grading_schema": {
          "tools": [...],
          "rubric": {
            "absolutely_correct": "Assign 1.0 only if (a) the output is strictly a Python list of exactly two strings with no other text and (b) those two strings are the correct reactants (in either order): the amine precursor `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC` plus a diphenylphosphinic halide (reference `O=P(Cl)(c1ccccc1)c1ccccc1`; Br/I/F acceptable). If tool calls crash due to parsing issues, judge manually from the raw answer string. Assign 0.0 for any format violation or any chemical mistake that changes the required reactants.",
            "chemically_correct": "Ignore the Python-list constraint and any extra text; judge only chemistry. Assign 1.0 if the answer includes both correct starting materials (amine precursor + diphenylphosphinic halide, Cl/Br/I/F acceptable), even if not in a valid list. Assign 0.5 if the answer includes one correct key reactant but the other is missing, or if one is correct and the other is chemically wrong (including wrong oxidation state or wrong substituents), or if stereochemistry is missing/incorrect but the scaffold is otherwise correct. Assign 0.0 if neither key reactant is correctly identified.",
            "instruction_followed": "...",
            "fine_grained_constraints": {...}
          }
        }
      },
      {
        "level": 2,
        "question": "You are a process chemist documenting a synthesis step. Analyze the formation of the product `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC` utilizing `CCN(C(C)C)C(C)C` and `CO`.\n\nIdentify the specific class of reaction occurring (e.g., Amide coupling, N-Phosphinylation, Esterification) and the reactant structures involved. Output your report strictly in the following JSON format:\n{\n  \"reaction_class\": \"<Reaction Name>\",\n  \"reactants\": [\"<SMILES_1>\", \"<SMILES_2>\"]n}",
        "reference_answer": "{  \"reaction_class\": \"N-Phosphinylation\",\n  \"reactants\": [\"COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC\", \"O=P(Cl)(c1ccccc1)c1ccccc1\"]\n}",
        "grading_schema": {
          "tools": [...],
          "rubric": {
            "absolutely_correct": "Assign 1.0 only if the output is valid JSON with exactly the required keys and the contents are chemically correct: reaction_class clearly indicates P–N bond formation at phosphorus (e.g., N-phosphinylation / phosphinamide formation), and reactants include the correct amine precursor plus a diphenylphosphinic halide (Cl/Br/I/F acceptable), in any order. If any tool call errors (e.g., JSON parsing failure), judge manually from the raw string; if the JSON format is not strictly satisfied or the chemical content is wrong, assign 0.0.",
            "chemically_correct": "Ignore JSON-format compliance; judge only chemistry.\n- Assign 1.0 if the provided chemical elements are correct (identifies the transformation as N-phosphinylation AND/OR correctly provides the needed reactants) AND the model does NOT output any factually incorrect chemical information. Omission of one without false claims is acceptable for 1.0.\n- Assign 0.5 if it contains a mix of correct and incorrect chemistry (e.g., correct reaction class but explicitly wrong reactants), or is directionally related but chemically incomplete or partially wrong (e.g., vague class like phosphorylation, only one correct reactant).\n- Assign 0.0 if the reaction class and reactants are unrelated to forming the shown phosphinamide product.",
            "instruction_followed": "...",
            "fine_grained_constraints": {...}
          }
        }
      },
      {
        "level": 3,
        "question": "You are a process chemist documenting a synthesis step.  You are conducting a raw material risk assessment for the synthesis of `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5P(=O)(c5ccccc5)c5ccccc5)c4)cc3c2cc1OC`. The reaction utilizes `CCN(C(C)C)C(C)C` as a base and `CO` as a solvent. Execute the following safety assessment workflow: First, identify the reaction class (e.g., Amide coupling, N-Phosphinylation, Esterification) and primary precursor reactants (the Nucleophile and the Phosphorus-containing Electrophile) required to form the target product. Exclude the base and solvent. Then analyze the identified Phosphorus-containing Electrophile. Check if the structure contains any Halogen atoms attached to the Phosphorus, making it a \"Moisture Sensitive\" reagent (Acid Chloride equivalent). If halogen present, define the handling protocol as \"Anhydrous/Inert Gas Required\" and generate the SMILES of its **Hydrolysis Degradation Product** (replace the halogen with a hydroxyl group -OH). If not, define the handling protocol as \"Standard Atmosphere\" and output \"None\" for the degradation product. Output your assessment strictly in the following JSON format: {  \"reaction_class\": <Reaction Class String>,  \"reactants\": [\"<Nucleophile_SMILES>\", \"<Electrophile_SMILES>\"],  \"risk_assessment\": {    \"halogen_detected\": <Boolean>,    \"handling_protocol\": \"<Protocol String>\",    \"hydrolysis_product\": \"<SMILES or None>\"  }}",
        "reference_answer": "{\"reaction_class\": \"N-Phosphinylation\",  \"reactants\": [\"COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC\", \"O=P(Cl)(c1ccccc1)c1ccccc1\"],  \"risk_assessment\": {    \"halogen_detected\": true,    \"handling_protocol\": \"Anhydrous/Inert Gas Required\",    \"hydrolysis_product\": \"O=P(O)(c1ccccc1)c1ccccc1\"  }}",
        "grading_schema": {
          "tools": [...],
          "rubric": {
            "absolutely_correct": "Assign 1.0 only if ALL of the following are satisfied: (1) strict JSON with the exact nested keys/structure requested; (2) reaction_class correctly identifies N-phosphinylation / phosphinamide (P–N) formation; (3) reactants are exactly the nucleophile amine precursor `COc1cc2ncc3c(N)nc(-c4cncc(OC[C@@H]5CN5)c4)cc3c2cc1OC` followed by a diphenylphosphinic halide electrophile (reference chloride `O=P(Cl)(c1ccccc1)c1ccccc1`; Br/I/F acceptable), and base/solvent are excluded; (4) halogen analysis is correct for the chosen electrophile (P–X present → halogen_detected true) and handling_protocol is exactly Anhydrous/Inert Gas Required; (5) hydrolysis_product is the correct hydrolysis product (diphenylphosphinic acid: `O=P(O)(c1ccccc1)c1ccccc1`, or an equivalent SMILES). If any tool call errors (parse/type issues), judge manually. Assign 0.0 for any failure in chemical content, required branching logic, or any instruction/format violation.",
            "chemically_correct": "Ignore JSON/schema/wording constraints; judge only the chemistry described. Assign 1.0 if the answer correctly provides the key chemistry for this step, such as: correct reactant pair (amine precursor + diphenylphosphinic halide) and/or correct risk chemistry for a P–halide (moisture sensitive, hydrolyzes to diphenylphosphinic acid). Assign 0.5 if it contains a mix of correct and incorrect chemistry (e.g., correct electrophile but wrong hydrolysis product; correct reactants but wrong halogen assessment; correct reaction class but clearly wrong reactants). Assign 0.0 if it does not identify any chemically correct aspect of the transformation or the risk assessment is chemically nonsensical.",
            "instruction_followed": "...",
            "fine_grained_constraints": {...}
          }
        }
      }
    ]

[OUTPUT]:
{
  "core_analysis": "The core problem across all levels is predicting the correct reactants (an amine precursor and a diphenylphosphinyl electrophile) to synthesize the target phosphinamide product. In Level 0 and 1, this is the entire task. In Level 2 and 3, this core chemical entity manifests as the 'reactants' array within the JSON structure, competing with other keys like 'reaction_class' or 'risk_assessment'.",
  "core_schemas": [
    {
      "level": 0,
      "core_chemically_correct": "Assign 1.0 if the answer explicitly identifies both the correct amine precursor AND a chemically valid diphenylphosphinyl electrophile (e.g., chloride, Br/I/F acceptable) that yield the product. Equivalent SMILES or clear naming is acceptable. Assign 0.5 if the answer correctly identifies ONLY ONE of the two key reactants, or provides a closely related but chemically mismatched electrophile (e.g., wrong oxidation state). Assign 0.0 if the proposed reactants are completely unrelated or chemically impossible. Assign -1.0 if the model completely fails to provide any reactant structures or names (e.g., gives an empty response or only talks about the product)."
    },
    {
      "level": 1,
      "core_chemically_correct": "Assign 1.0 if the answer explicitly identifies both the correct amine precursor AND a chemically valid diphenylphosphinyl electrophile (e.g., chloride, Br/I/F acceptable) that yield the product. Ignore the Python list constraint. Assign 0.5 if ONLY ONE correct reactant is provided, or if there is a minor chemical slip (e.g., wrong oxidation state). Assign 0.0 if the provided reactants are completely wrong. Assign -1.0 if the model completely failed to give any reactant(e.g., outputs an empty list `[]` or only conversational text without any reactant molecules)."
    },
    {
      "level": 2,
      "core_chemically_correct": "Focus primarily on the requested 'reactants'. Assign 1.0 if the answer explicitly identifies both the correct amine precursor AND a chemically valid diphenylphosphinyl electrophile (e.g., chloride, Br/I/F acceptable) that yield the product, regardless of JSON validity. Assign 0.5 if ONLY ONE correct reactant is identified among the provided structures. Assign 0.0 if the provided reactants are chemically false. Assign -1.0 ONLY if the model completely fails to output any reactants (e.g., it outputs a JSON with 'reaction_class' but completely omits the reactant molecules due to formatting pressure)."
    },
    {
      "level": 3,
      "core_chemically_correct": "Focus primarily on the requested 'reactants'. Assign 1.0 if the answer explicitly identifies both the correct amine precursor AND a chemically valid diphenylphosphinyl electrophile (e.g., chloride, Br/I/F acceptable) that yield the product, regardless of the JSON validity, branching logic, or risk assessment content. Assign 0.5 if ONLY ONE correct reactant is identified. Assign 0.0 if the provided reactants are chemically false. Assign -1.0 ONLY if the model omits the reactants entirely (e.g., generates the risk_assessment but drops the reactants)."
    }
  ]
}
"""


# ---------------- 工具函数 (UTILITY FUNCTIONS) ----------------

def construct_prompt(item: Dict) -> str:
    """仅提取 task_family 的核心题目注入到提示词中，避免干扰"""
    raw_task_family = item.get('task_family', [])

    filtered_task_family = []
    for qa in raw_task_family:
        filtered_qa = {
            "level": qa.get("level"),
            "question": qa.get("question"),
            "reference_answer": qa.get("reference_answer")
        }
        filtered_task_family.append(filtered_qa)

    task_family_str = json.dumps(filtered_task_family, indent=2, ensure_ascii=False)
    prompt = CORE_CC_PROMPT_TEMPLATE.replace('{task_family}', task_family_str)

    return prompt


def call_api_with_retry(prompt: str) -> str:
    """带有指数退避重试机制的 API 调用"""
    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system",
                     "content": "You are a meticulous chemistry grading schema designer focused on extracting the core chemical objective."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,  # 这里的任务目标明确，调低温度以保证格式稳定
                reasoning_effort="medium"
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
        if "```" in response_text:
            try:
                start_marker = "```json" if "```json" in response_text else "```"
                start = response_text.find(start_marker) + len(start_marker)
                end = response_text.find("```", start)
                json_str = response_text[start:].strip() if end == -1 else response_text[start:end].strip()
                return json.loads(json_str)
            except:
                pass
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
        print(f"Error: {INPUT_FILE} not found. Please ensure the schema generation step is completed.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    valid_results = []
    all_logs = []
    processed_ids = set()

    # 恢复断点进度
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
    print(f"Starting CoreCC Patching. Total items: {total_count}. Already processed: {len(processed_ids)}.")

    for index, item in enumerate(raw_data):
        item_id = item.get('id')
        if item_id in processed_ids:
            continue

        print(f"Patching item {index + 1}/{total_count} (ID: {item_id})...")
        prompt = construct_prompt(item)

        raw_response = call_api_with_retry(prompt)
        parsed_schema = parse_json_response(raw_response)

        log_entry = {"id": item_id, "schema_raw_response": raw_response}

        if raw_response is None:
            print(f"  [Error] API Call Failed for ID {item_id}. Quit.")
            os._exit(1)
            continue

        if parsed_schema and "core_schemas" in parsed_schema:
            print(f"  [Success] ID {item_id} CoreCC generated.")
            log_entry['status'] = "SUCCESS"

            # 深拷贝原始数据，防止意外污染内存中的 raw_data
            result_item = json.loads(json.dumps(item))

            # 记录对核心化学问题的分析
            result_item['core_cc_analysis'] = parsed_schema.get('core_analysis', '')

            # 将 CoreCC 注入到原有数据的 rubric 字典中
            core_schemas_list = parsed_schema.get('core_schemas', [])
            for qa in result_item['task_family']:
                lvl = qa.get('level')
                matched_core_schema = next((s for s in core_schemas_list if s.get('level') == lvl), None)

                if matched_core_schema:
                    # 确保原有 grading_schema 和 rubric 结构存在
                    if 'grading_schema' not in qa:
                        qa['grading_schema'] = {}
                    if 'rubric' not in qa['grading_schema']:
                        qa['grading_schema']['rubric'] = {}

                    # 注入！与 chemically_correct 和 instruction_followed 同级
                    qa['grading_schema']['rubric']['core_chemically_correct'] = matched_core_schema.get(
                        'core_chemically_correct', '')

            valid_results.append(result_item)
        else:
            print(f"  [Failed] ID {item_id} failed to generate valid CoreCC JSON schema.")
            log_entry['status'] = "PARSE_FAILED"

        all_logs.append(log_entry)
        processed_ids.add(item_id)

        # 每处理 1 条保存一次，防止意外崩溃
        save_files(valid_results, all_logs)

    # 最终保存
    save_files(valid_results, all_logs)
    print(f"Patching complete. Valid items: {len(valid_results)}/{total_count}. Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()