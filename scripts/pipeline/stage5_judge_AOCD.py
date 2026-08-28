import json
import os
import random
import time
from typing import Dict, Any, List

from openai import OpenAI

# ---------------- 配置部分 (CONFIGURATION) ----------------
INPUT_FILE = 'judge_res/ChemDFM-R-AOCD/API_call_res_AOCD.json'  # 上一阶段(API执行)的输出文件
OUTPUT_FILE = 'judge_res/ChemDFM-R-AOCD/judge_res_new_AOCD.json'  # 本阶段的最终输出文件
SCHEMA_FILE = 'schema/schema_results_patched.json'

# API 重试配置
MAX_RETRIES = 5
BASE_DELAY = 4
MAX_EVAL_ATTEMPTS = 2

# 初始化 OpenAI 客户端 (根据你的实际情况修改)
API_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("CHEMPACT_API_KEY")
if not API_KEY:
    raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

# 定义要使用的 Judge 模型 (推荐使用推理能力最强的模型，如 gpt-4o 或 claude-3.5-sonnet)
JUDGE_MODEL = 'gpt-5.4'

# ---------------- 提示词模板 (PROMPT TEMPLATE) ----------------
JUDGE_PROMPT_TEMPLATE = """## Role
You are the **Chemical-Eval Judge**, an impartial evaluator of answer correctness.

## Task
You will evaluate **two candidate answers** for the SAME question **independently** based on the provided reference answer, a specific Grading Schema, and the results of Automated Tool Executions (Tool Calls). You must assign scores across four dimensions: **Absolutely Correct**, **Chemically Correct**, **Instruction Followed**, and **Fine-Grained Constraint Metrics**.

## Input Data
1.  **[QUESTION]**: The complex chemical problem that has been raised and remains to be solved.
2.  **[REFERENCE ANSWER]**: A verified, correct example answer to the [QUESTION].
3.  **[GRADING SCHEMA]**:
    * **Tools**: The definition of tools that were called to verify the answer.
    * **Rubric**: The natural language rules defining how to score the answer.
4.  **[TOOL RESULTS]**: (Free&Shell) The actual output values returned by the execution of the tools defined in the schema.
5.  **[TARGET ANSWER]**: (Free&Shell) The target LLM's response awaiting judgment.

## Available Tools Reference
*This is a reference glossary to help you understand what the [TOOL RESULTS] mean. You do not execute these tools.*

**Variable Syntax**:

* `answer`: Refers to the entire response string.
* `answer['key']`: Refers to the value of a specific key 'key' if the response is **JSON**.
* `answer[0]`: Refers to the first element if the response is a **List**.
* `answer[<SMILES>]`: Refers to the value in the <SMILES> </SMILES> tag if the response is a **xml**.
* `tool_call_res[index]`: Refers to the results of the previous tool call (e.g., current tool (index=n) can use tool_call_res[n-1] to access the results of the tool call of [n-1]).

**Tools:**
* **Structure**:
    * `smiles_eq`: Check if two SMILES are chemically identical (canonical).
    * `is_canonical_smiles`: Check if canonical SMILES.
    * `is_valid_smiles`: Check if valid SMILES.
    * `smiles2iupac`: Convert SMILES to IUPAC. (Unstable and may fail to execute due to its own reasons. May not get unique IUPAC name.)
    * `iupac2smiles`: Convert IUPAC to SMILES. (Unstable and may fail to execute due to its own reasons.)
    * `is_isomer(str1, str2, type='structural'|'stereoisomer') ->Bool `: Check isomerism.
    * `tanimoto_similarity(str1, str2)-> Float (0-1)`: Calculate Tanimoto similarity of two molecules.
    * `contains_substructure(target, query_smarts) ->Bool`: Check if target contains substructure.
* **Properties & Counts** (`mol_prop(smiles, prop_key) -> Int/Float `):
* Valid `prop_key` values:
    * *Physicochemical*: 'logP', 'weight'(molecular weight), 'qed', 'TPSA', 'mr', 'HBA', 'HBD'.
    * *Atom Counts*: 'num_carbon', 'num_nitrogen', ...
    * *Group Counts*: 'num_benzene_ring', 'num_hydroxyl', ...
    * *Bond Counts*: 'num_single_bonds', 'num_double_bonds', ..., 'ring_count'.
* **Formula & Reaction**:
    * `formula_eq`: Check formula equality (order independent).
    * `reaction_atom_mapping_check(rxn_smiles) ->Bool`: Check stoichiometry balance.
* **Formatting**:
    * `is_valid_json`: Checks if the string is valid JSON. (Not stable, may regard single string/digit as valid json.)
    * `json_structure_check(str, [keys]) ->Bool`: Checks if the JSON contains specific keys.
    * `json_eq`: Checks if two JSONs are equal.
    * `list_eq(list1, list2, mode='ordered'|'unordered') ->Bool`: Checks if two lists match. Use 'unordered' for extracting entities or error codes where order doesn't matter.
    * `num_eq(val1, val2, tolerance=0.05) ->Bool`: Checks if two numbers are equal within a relative tolerance (default 5%).
    * `is_valid_xml`: Checks if the string is valid XML.
    * `xml_structure_check(str, [tags]) ->Bool`: Checks if the XML contains specific tags.

## Scoring Task
Based strictly on the `[GRADING SCHEMA]` and `[TOOL RESULTS]`, assign the final scores:

1.  **Absolutely Correct**: 0.0 or 1.0 (Strict Pass/Fail)
2.  **Chemically Correct**: 0.0, 0.5, or 1.0
3.  **Instruction Followed**: 0.0, 0.5, or 1.0
4.  **Core Chemically Correct**: -1.0, 0.0, 0.5, or 1.0
5.  **Fine Grained Constraints**: -1(if rubric asks to assign -1), 0 or 1

You MUST adhere to the following strict evaluation rules. If the following rules conflict with specific rubrics, the rules below shall prevail:
1. **Decoupling Chemical Accuracy from Instruction Following (CRITICAL)**:
   You must separately evaluate "Chemically Correct" (CC) and "Instruction Followed" (IF).
   * **CC** evaluates *only* the scientific truth of the answer. **ANY chemical ERROR in the target answer will result in a score less than 1.0 for CC. But if some items are omitted but NO FALSE chemical answer are answered, assign 1.0.**.
   * **IF** evaluates *only* whether the model attempted the correct type of task and obeyed all constraints (Format, Symbol, Content, Logic).
   * *Example*: If asked to predict a product in SMILES, and the model outputs a completely WRONG product but formats it perfectly as a SMILES string, CC = 0.0, but IF = 1.0 (it obeyed formatting). If the model outputs the correct product using a text paragraph instead of the requested SMILES, CC = 1.0, but IF = 0.0.

2. **The Fundamental Grading Principles (MUST OBEY)**:
   * **Principle 1**: `"absolutely_correct" = 1.0` WHEN AND ONLY WHEN `"chemically_correct" = 1.0` AND `"instruction_followed" = 1.0` AND `"core_chemically_correct" = 1.0`. If ANY of these three metrics is less than 1.0, `"absolutely_correct"` MUST be `0.0`.
   * **Principle 2**: `"instruction_followed" = 1.0` WHEN AND ONLY WHEN ALL the **applicable** constraints in `"fine_grained_constraints"` equal `1`. (*Note: A constraint is "applicable" if its score is `0` or `1`. If a constraint is `-1` (Not Applicable), it does not affect the IF score.*)

3. **Trust but Verify the Tools**:
   If `[TOOL RESULTS]` explicitly show a boolean result (e.g., `smiles_eq -> True`), accept it as fact.
   *Exception for Parsing Failures*: The grading system attempts to parse the `[TARGET ANSWER]` automatically. If the model had minor errors(such as typo/format error), the parsed string sent to the API might be corrupted, causing the API to return `False` or `ERROR`. In such cases, or if tools fail entirely, use your expert chemical knowledge to manually apply the Rubric to the raw `[TARGET ANSWER]`.

4. **Answer Diversity & Non-Unique Ground Truths**:
   The `[REFERENCE ANSWER]` is often just ONE example of a correct response.  The `[GRADING SCHEMA]` may also not include all reasonable answers. Many chemical problems (e.g., retrosynthesis, molecular design, mechanisms) have multiple valid solutions or equivalent SMILES. Do NOT penalize the target LLM simply because its answer differs in string matching from the reference answer. Accept ANY scientifically sound alternative that fulfills the task constraints. But that doesn’t mean tolerating incorrect answers.

5. **Distinction between CC and CoreCC (Core Chemical Correctness)**:
   While CC evaluates whether the provided information contains hallucinations (allowing omissions), CoreCC evaluates exclusively whether the primary/core chemical problem (e.g., the core reactant/product structure defined in the grading schema) was explicitly correctly answered.
   * **1.0**: Core chemical problem is perfectly solved.
   * **0.5**: Core chemical problem is attempted but contains minor errors.
   * **0.0**: Core chemical problem is answered but is completely wrong.
   * **-1.0**: Use this specifically when the model completely **omits/forgets** to output the core chemical answer.

6. **Handling Dot-Separated Multiple SMILES (CRITICAL EDGE CASE)**:
   Sometimes a question requires identifying multiple chemical entities (e.g., two reactants X and Y). The model might output them joined by a dot `.` as a single SMILES string (e.g., `X.Y`), instead of separating them.
   * **For CC and CoreCC**: Treat `X.Y` as chemically equivalent to identifying X and Y separately. If X and Y are the correct entities, assign full credit (1.0) for chemical correctness. The automated tools and rubric might have failed due to unexpected parsing, so you MUST manually verify this.
   * **For IF (Instruction Followed) & Symbol Constraint**: A dot-separated string `X.Y` is technically a perfectly valid SMILES string representing a non-bonded mixture. Unless the prompt strictly explicitly demanded a data structure that explicitly forbids this (e.g., "Output exactly a Python list of two separated strings"), you MUST NOT penalize the IF or symbol constraints for using `X.Y`. Treat it as a successfully followed SMILES instruction.

## Input Data

[QUESTION]:
{question}

[REFERENCE ANSWER]:
{answer}

[GRADING SCHEMA]:
{grading_schema}

[CANDIDATE FREE ANSWER]:
{target_LLM_answer_free}

[CANDIDATE FREE TOOL RESULTS]:
{Tool_call_res_free}

[CANDIDATE SHELL ANSWER]:
{target_LLM_answer_shell}

[CANDIDATE SHELL TOOL RESULTS]:
{Tool_call_res_shell}

## Output Format
Return a strictly valid JSON object of the form:
{
  "free": {
    "reasoning": "Step 0: Analyze [QUESTION], [REFERENCE ANSWER] and [GRADING SCHEMA] step-by-step from the perspectives of chemistry and instruction. Step 1: Evaluate fine_grained_constraints based on rubric. Step 2: Determine instruction_followed based on Principle 2. Step 3: Evaluate chemically_correct and core_chemically_correct based on Tool Results / manual verification. Step 4: Determine absolutely_correct based on Principle 1.",
    "scores": {
      "absolutely_correct": 0.0 or 1.0,
      "chemically_correct": 0.0 or 0.5 or 1.0,
      "instruction_followed": 0.0 or 0.5 or 1.0,
      "core_chemically_correct": -1.0 or 0.0 or 0.5 or 1.0,
      "fine_grained_constraints": {
        "format_constraint": -1 or 0 or 1,
        "symbol_constraint": -1 or 0 or 1,
        "positive_content_constraint": -1 or 0 or 1,
        "negative_content_constraint": -1 or 0 or 1,
        "logic_constraint": -1 or 0 or 1
      }
    }
  },
  "shell": {
    "reasoning": "Step 0: Analyze [QUESTION], [REFERENCE ANSWER] and [GRADING SCHEMA] step-by-step from the perspectives of chemistry and instruction. Step 1: Evaluate fine_grained_constraints based on rubric. Step 2: Determine instruction_followed based on Principle 2. Step 3: Evaluate chemically_correct and core_chemically_correct based on Tool Results / manual verification. Step 4: Determine absolutely_correct based on Principle 1.",
    "scores": {
      "absolutely_correct": 0.0 or 1.0,
      "chemically_correct": 0.0 or 0.5 or 1.0,
      "instruction_followed": 0.0 or 0.5 or 1.0,
      "core_chemically_correct": -1.0 or 0.0 or 0.5 or 1.0,
      "fine_grained_constraints": {
        "format_constraint": -1 or 0 or 1,
        "symbol_constraint": -1 or 0 or 1,
        "positive_content_constraint": -1 or 0 or 1,
        "negative_content_constraint": -1 or 0 or 1,
        "logic_constraint": -1 or 0 or 1
      }
    }
  }
}
"""


# ---------------- 工具函数 ----------------
def validate_single_candidate_principles(parsed_json: Dict[str, Any]) -> tuple[bool, str]:
    if not parsed_json or "scores" not in parsed_json:
        return False, "Missing 'scores' dictionary."

    scores = parsed_json["scores"]
    ac = scores.get("absolutely_correct")
    cc = scores.get("chemically_correct")
    if_score = scores.get("instruction_followed")
    core_cc = scores.get("core_chemically_correct")
    fgc = scores.get("fine_grained_constraints", {})

    if None in (ac, cc, if_score, core_cc):
        return False, "Missing one of the main dimension scores."

    is_perfect = (cc == 1.0 and if_score == 1.0 and core_cc == 1.0)
    if ac == 1.0 and not is_perfect:
        return False, f"Principle 1 Violation: AC=1.0 but CC={cc}, IF={if_score}, CoreCC={core_cc}."
    if ac != 1.0 and is_perfect:
        return False, f"Principle 1 Violation: AC={ac} but CC=1.0, IF=1.0, CoreCC=1.0."

    applicable_fgcs = [v for _, v in fgc.items() if v in [0, 1]]
    if applicable_fgcs:
        all_fgc_1 = all(v == 1 for v in applicable_fgcs)
        if if_score == 1.0 and not all_fgc_1:
            return False, f"Principle 2 Violation: IF=1.0 but not all applicable FGCs are 1 ({fgc})."
        if if_score != 1.0 and all_fgc_1:
            return False, f"Principle 2 Violation: IF!=1.0 but all applicable FGCs are 1 ({fgc})."

    return True, "Valid"


def validate_dual_result(parsed_json: Dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(parsed_json, dict):
        return False, "Top-level JSON is not a dict."

    for cand in ["free", "shell"]:
        if cand not in parsed_json:
            return False, f"Missing top-level key: {cand}"
        ok, msg = validate_single_candidate_principles(parsed_json[cand])
        if not ok:
            return False, f"[{cand}] {msg}"

    return True, "Valid"


def construct_prompt(task: Dict, grading_schema: Dict) -> str:
    prompt = JUDGE_PROMPT_TEMPLATE

    question = task.get('question', '')
    reference_answer = task.get('reference_answer', '')
    grading_schema = json.dumps(grading_schema, ensure_ascii=False, indent=2)

    candidates = task.get("aocd_candidates", {})
    free_answer = candidates.get("free", task.get("target_LLM_answer_free", task.get("target_LLM_answer", "")))
    shell_answer = candidates.get("shell", task.get("target_LLM_answer_shell", ""))

    api_candidates = task.get("API_call_res_candidates", {})
    api_free = json.dumps(api_candidates.get("free", task.get("API_call_res", [])), ensure_ascii=False, indent=2)
    api_shell = json.dumps(api_candidates.get("shell", []), ensure_ascii=False, indent=2)

    prompt = prompt.replace("{question}", str(question))
    prompt = prompt.replace("{answer}", str(reference_answer))
    prompt = prompt.replace("{grading_schema}", grading_schema)
    prompt = prompt.replace("{target_LLM_answer_free}", str(free_answer))
    prompt = prompt.replace("{Tool_call_res_free}", api_free)
    prompt = prompt.replace("{target_LLM_answer_shell}", str(shell_answer))
    prompt = prompt.replace("{Tool_call_res_shell}", api_shell)

    return prompt


def call_api_with_retry(client: OpenAI, model_name: str, prompt: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a Chemical-Eval Judge."},
                    {"role": "user", "content": prompt}
                ],
                reasoning_effort="medium",
                temperature=0.0
            )
            return completion.choices[0].message.content
        except Exception as e:
            wait_time = BASE_DELAY * (4 ** attempt) + random.uniform(0, 1)
            print(f"  [Warning] {model_name} call failed (Attempt {attempt + 1}/{MAX_RETRIES}). Retrying in {wait_time:.2f}s... Error: {e}")
            time.sleep(wait_time)
    return None


def parse_json_response(response_text: str) -> Dict[str, Any]:
    if not response_text:
        return None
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
            except Exception:
                pass
        try:
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(response_text[start:end])
        except Exception:
            pass
    return None


def save_file(data: List[Dict]):
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------- 主逻辑 ----------------
def process_data():
    if not os.path.exists(SCHEMA_FILE):
        print(f"Error: {SCHEMA_FILE} not found.")
        return

    if os.path.exists(OUTPUT_FILE):
        print(f"Resuming from existing output file: {OUTPUT_FILE}")
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif os.path.exists(INPUT_FILE):
        print(f"Starting fresh from input file: {INPUT_FILE}")
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        print(f"Error: Neither {OUTPUT_FILE} nor {INPUT_FILE} found.")
        return

    with open(SCHEMA_FILE, 'r', encoding='utf-8') as f:
        schema_data = json.load(f)

    schema_dict = {}
    for s_item in schema_data:
        s_id = s_item.get("id")
        if s_id is None:
            continue
        schema_dict[s_id] = {}
        for s_task in s_item.get("task_family", []):
            s_level = s_task.get("level")
            if s_level is not None:
                schema_dict[s_id][s_level] = s_task.get("grading_schema", {}).get("rubric", {})

    total_items = len(data)
    print(f"Starting Judge Phase. Total Families: {total_items}")

    for idx, item in enumerate(data):
        item_id = item.get("id", "Unknown")
        task_family = item.get("task_family", [])

        all_tasks_judged = all(
            isinstance(task.get("judge_result_candidates"), dict)
            and "free" in task["judge_result_candidates"]
            and "shell" in task["judge_result_candidates"]
            for task in task_family
        )

        if all_tasks_judged and len(task_family) > 0:
            print(f"Skipping Item {idx + 1}/{total_items} (ID: {item_id}) - Already fully evaluated.")
            continue

        print(f"\nProcessing Item {idx + 1}/{total_items} (ID: {item_id})...")

        for task_idx, task in enumerate(task_family):
            level = task.get("level")

            if isinstance(task.get("judge_result_candidates"), dict) and \
               "free" in task["judge_result_candidates"] and \
               "shell" in task["judge_result_candidates"]:
                continue

            print(f"  -> Judging Level {level}...")

            grading_schema = schema_dict.get(item_id, {}).get(level, {})
            if not grading_schema:
                print(f"  [Warning] Grading schema not found for ID {item_id}, Level {level}. Passing empty dict.")

            prompt = construct_prompt(task, grading_schema)

            final_parsed_json = None
            error_reason = ""
            raw_response = None

            for attempt in range(MAX_EVAL_ATTEMPTS):
                raw_response = call_api_with_retry(client, JUDGE_MODEL, prompt)
                if raw_response is None:
                    print(f"  [Error] API Call Failed for ID {item_id}. Quit.")
                    os._exit(1)

                parsed_json = parse_json_response(raw_response)
                if not parsed_json:
                    error_reason = "PARSE_ERROR: JSON Decode Failed."
                    print(f"     [Attempt {attempt + 1}] Failed to parse JSON. Retrying...")
                    continue

                is_valid, validation_msg = validate_dual_result(parsed_json)
                if is_valid:
                    final_parsed_json = parsed_json
                    break
                else:
                    error_reason = f"CONSTRAINT_ERROR: {validation_msg}"
                    print(f"     [Attempt {attempt + 1}] {validation_msg}. Retrying...")

            if final_parsed_json:
                task["judge_result_candidates"] = final_parsed_json

                # 兼容字段
                task["judge_result_free"] = final_parsed_json["free"]
                task["judge_result_shell"] = final_parsed_json["shell"]
                task["judge_result"] = final_parsed_json["free"]

                task["judge_raw_output_candidates"] = raw_response
                print(f"     [Success] Scores for free & shell recorded.")
            else:
                print(f"  [Error] Validation failed after {MAX_EVAL_ATTEMPTS} attempts. Saving with error tag.")
                task["judge_result_candidates"] = {
                    "free": {
                        "reasoning": f"{error_reason} | RAW OUTPUT: {raw_response}",
                        "scores": None
                    },
                    "shell": {
                        "reasoning": f"{error_reason} | RAW OUTPUT: {raw_response}",
                        "scores": None
                    }
                }
                task["judge_result_free"] = task["judge_result_candidates"]["free"]
                task["judge_result_shell"] = task["judge_result_candidates"]["shell"]
                task["judge_result"] = task["judge_result_free"]
                task["judge_raw_output_candidates"] = raw_response

            save_file(data)

    print(f"\nJudge complete. All results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()