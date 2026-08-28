import json
import os
import random
import time
from typing import Dict, Any, List, Tuple, Optional

import httpx
from openai import OpenAI

from tool_API import *

# ---------------- Configuration ----------------
INPUT_FILE = 'judge_res/ChemLLM/API_call_res.json'  # 上一阶段(API执行)的输出文件
OUTPUT_FILE = 'judge_res/ChemLLM/judge_res_new.json'  # 本阶段的最终输出文件
SCHEMA_FILE = 'schema/schema_results_patched.json'

MAX_RETRIES = 3
BASE_DELAY = 4
MAX_EVAL_ATTEMPTS = 2
MAX_JUDGE_TOOL_ROUNDS = 32
MAX_TOOL_OUTPUT_CHARS = 4000

ENABLE_WEB_SEARCH_ON_RETRY_ONLY = False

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
    retries=3 # 这里的重试是底层的 TCP/HTTP 重试，不影响你业务逻辑的重试
)

# 使用自定义的 Transport 和 Timeout
custom_http_client = httpx.Client(
    timeout=custom_timeout,
    transport=transport,
    limits=limits
)

API_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("CHEMPACT_API_KEY")
if not API_KEY:
    raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
    http_client=custom_http_client
)

JUDGE_MODEL = 'gpt-5.2'

# ---------------- Prompt ----------------
JUDGE_PROMPT_TEMPLATE = """## Role
You are the **Chemical-Eval Judge**, an impartial evaluator of answer correctness.

## Task
Your task is to evaluate a single Question-Target Answer pair based on the provided reference answer, a specific Grading Schema, and the results of Automated Tool Executions (Tool Calls) and grade for [TARGET ANSWER]. If needed, you may also call additional chemistry / formatting tools to verify ambiguous facts, repair parser failures, or test alternative valid answers. You must assign scores across five dimensions: **Absolutely Correct**, **Chemically Correct**, **Core Chemically Correct**, **Instruction Followed**, and **Fine-Grained Constraint Metrics**.

## Input Data
1.  **[QUESTION]**: The complex chemical problem that has been raised and remains to be solved.
2.  **[REFERENCE ANSWER]**: A verified, correct example answer to the [QUESTION].
3.  **[GRADING SCHEMA]**:
    * **Tools**: The definition of tools that were called to verify the answer.
    * **Rubric**: The natural language rules defining how to score the answer.
4.  **[TOOL RESULTS]**: The actual output values returned by the execution of the tools defined in the schema.
5.  **[TARGET ANSWER]**: The target LLM's response awaiting judgment.

## Callable Tool Policy
- Prefer precomputed **[TOOL RESULTS]** first.
- Call extra tools only when they are necessary or can materially change scoring.
- Good reasons to call a tool include:
  - parser / extraction failure in precomputed tools;
  - multiple valid chemical answers may exist;
  - manual chemical verification is needed for SMILES / formulas / substructures / counts / JSON / XML / lists / numbers;
  - you suspect a tool was applied to corrupted arguments.
- Do NOT call tools for trivial facts already proven by the precomputed results.

## Available Tools Reference
*You may call tools. You do not need to restate their definitions.*

**Variable reference reminder for interpreting precomputed results only**:
* `answer`: Refers to the entire response string.
* `answer['key']`: Refers to the value of a specific key 'key' if the response is **JSON**.
* `answer[0]`: Refers to the first element if the response is a **List**.
* `answer[<SMILES>]`: Refers to the value in the <SMILES> </SMILES> tag if the response is a **xml**.
* `tool_call_res[index]`: Refers to the results of the previous tool call (e.g., current tool (index=n) can use tool_call_res[n-1] to access the results of the tool call of [n-1]).

## Scoring Task
Return final scores according to the rubric, the precomputed tool results, and any extra tool calls you made.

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
   *Exception for Parsing Failures*: The grading system attempts to parse the `[TARGET ANSWER]` automatically. If the model had minor errors(such as typo/format error), the parsed string sent to the API might be corrupted, causing the API to return `False` or `ERROR`. In such cases, or if tools fail entirely, you should use extra callable tools and your expertise to re-evaluate, or use your expert chemical knowledge to manually apply the Rubric to the raw `[TARGET ANSWER]`.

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

[TOOL RESULTS]:
{Tool_call_res}

[GRADING SCHEMA]:
{grading_schema}

[TARGET ANSWER]:
{target_LLM_answer}

## Output Format
Return a strictly valid JSON object:
{
  "reasoning": " Step 0: Analyze [QUESTION], [REFERENCE ANSWER] and [GRADING SCHEMA] step-by-step from the perspectives of chemistry and instruction. Step 1: Evaluate fine_grained_constraints based on rubric. Step 2: Determine instruction_followed based on Principle 2. Step 3: Evaluate chemically_correct and core_chemically_correct based on Tool Results / manual verification. Step 4: Determine absolutely_correct based on Principle 1.",
  "scores": {
    "absolutely_correct": 0.0 or 1.0,
    "chemically_correct": 0.0, 0.5, or 1.0,
    "instruction_followed": 0.0, 0.5, or 1.0,
    "core_chemically_correct": -1.0, 0.0, 0.5, or 1.0,
    "fine_grained_constraints": {
    "format_constraint": -1, 0, or 1,
    "symbol_constraint": -1, 0, or 1,
    "positive_content_constraint": -1, 0, or 1,
    "negative_content_constraint": -1, 0, or 1,
    "logic_constraint": -1, 0, or 1
  }
}

"""


# ---------------- Tool Registry ----------------
# 说明：这里把 tool_API.py 中可安全调用的函数显式注册成 OpenAI function tools。
#      优先允许 schema 中声明过的工具，同时附加少量通用校验工具。

MOL_PROP_ENUM = [
    'logP', 'weight', 'qed', 'TPSA', 'mr', 'HBA', 'HBD',
    'num_carbon', 'num_nitrogen', 'num_oxygen', 'num_fluorine',
    'num_phosphorus', 'num_sulfur', 'num_chlorine', 'num_bromine',
    'num_iodine', 'num_boron', 'num_silicon',
    'num_benzene_ring', 'num_hydroxyl', 'num_aldehyde', 'num_ketone',
    'num_carboxyl', 'num_ester', 'num_amide', 'num_amine', 'num_nitro',
    'num_halo', 'num_nitrile', 'num_thiol', 'num_sulfoxide',
    'num_sulfone', 'num_borane', 'num_thioether', 'num_sulfide',
    'num_single_bonds', 'num_double_bonds', 'num_triple_bonds',
    'num_aromatic_bonds', 'ring_count', 'rot_bonds', 'num_rotatable_bonds'
]

# ---------------- web_search proxy ----------------
def extract_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text

    chunks = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for c in getattr(item, "content", []) or []:
            c_type = getattr(c, "type", None)
            if c_type in ("output_text", "text"):
                t = getattr(c, "text", None)
                if t:
                    chunks.append(t)
    return "\n".join(chunks).strip()

def web_search_proxy(query: str) -> str:
    """
    本地代理：内部用一次性 Responses + built-in web_search。
    不参与多轮状态，不用 previous_response_id。
    """
    concise_prompt = (
        "Search the web and return a concise factual summary strictly relevant to this query. "
        "Prefer authoritative sources. Keep it short and directly useful for evaluating an answer.\n\n"
        f"Query: {query}"
    )

    candidate_tools = [
        [{"type": "web_search"}],
        [{"type": "web_search_preview"}],
    ]

    last_err = None
    for tools in candidate_tools:
        try:
            resp = client.responses.create(
                model=JUDGE_MODEL,
                input=concise_prompt,
                tools=tools,
                tool_choice="auto"
            )
            text = extract_response_text(resp)
            return text if text else "ERROR: Empty web search result."
        except Exception as e:
            last_err = str(e)

    return f"ERROR: web_search_proxy failed: {last_err}"

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "smiles_eq": {
        "callable": smiles_eq,
        "description": "Check whether two SMILES strings are chemically identical by canonical comparison.",
        "parameters": {
            "type": "object",
            "properties": {
                "str1": {"type": "string"},
                "str2": {"type": "string"}
            },
            "required": ["str1", "str2"],
            "additionalProperties": False
        }
    },
    "is_canonical_smiles": {
        "callable": is_canonical_smiles,
        "description": "Check whether a SMILES string is already in canonical form.",
        "parameters": {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
            "additionalProperties": False
        }
    },
    "is_valid_smiles": {
        "callable": is_valid_smiles,
        "description": "Check whether the input contains a valid SMILES string.",
        "parameters": {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
            "additionalProperties": False
        }
    },
    "smiles2iupac": {
        "callable": smiles2iupac,
        "description": "Convert SMILES to an IUPAC name. This tool may fail due to external dependency instability.",
        "parameters": {
            "type": "object",
            "properties": {"smiles": {"type": "string"}},
            "required": ["smiles"],
            "additionalProperties": False
        }
    },
    "iupac2smiles": {
        "callable": iupac2smiles,
        "description": "Convert an IUPAC name to SMILES. This tool may fail due to external dependency instability.",
        "parameters": {
            "type": "object",
            "properties": {"iupac": {"type": "string"}},
            "required": ["iupac"],
            "additionalProperties": False
        }
    },
    "is_isomer": {
        "callable": is_isomer,
        "description": "Check whether two molecules are structural isomers or stereoisomers.",
        "parameters": {
            "type": "object",
            "properties": {
                "str1": {"type": "string"},
                "str2": {"type": "string"},
                "type": {"type": "string", "enum": ["structural", "stereoisomer"]}
            },
            "required": ["str1", "str2", "type"],
            "additionalProperties": False
        }
    },
    "tanimoto_similarity": {
        "callable": tanimoto_similarity,
        "description": "Compute Tanimoto similarity between two molecular fingerprints.",
        "parameters": {
            "type": "object",
            "properties": {
                "str1": {"type": "string"},
                "str2": {"type": "string"}
            },
            "required": ["str1", "str2"],
            "additionalProperties": False
        }
    },
    "contains_substructure": {
        "callable": contains_substructure,
        "description": "Check whether a target molecule contains a SMARTS substructure.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "query_smarts": {"type": "string"}
            },
            "required": ["target", "query_smarts"],
            "additionalProperties": False
        }
    },
    "mol_prop": {
        "callable": mol_prop,
        "description": "Compute a molecular property or count from a molecule represented as SMILES.",
        "parameters": {
            "type": "object",
            "properties": {
                "mol_input": {"type": "string"},
                "prop": {"type": "string", "enum": MOL_PROP_ENUM}
            },
            "required": ["mol_input", "prop"],
            "additionalProperties": False
        }
    },
    "formula_eq": {
        "callable": formula_eq,
        "description": "Check whether two molecular formulas or formula-equivalent structures are equal.",
        "parameters": {
            "type": "object",
            "properties": {
                "str1": {"type": "string"},
                "str2": {"type": "string"}
            },
            "required": ["str1", "str2"],
            "additionalProperties": False
        }
    },
    "reaction_atom_mapping_check": {
        "callable": reaction_atom_mapping_check,
        "description": "Check whether a reaction SMILES is atom-balanced / stoichiometrically balanced.",
        "parameters": {
            "type": "object",
            "properties": {"rxn_smiles": {"type": "string"}},
            "required": ["rxn_smiles"],
            "additionalProperties": False
        }
    },
    "is_valid_json": {
        "callable": is_valid_json,
        "description": "Check whether a string is valid JSON.",
        "parameters": {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
            "additionalProperties": False
        }
    },
    "json_structure_check": {
        "callable": json_structure_check,
        "description": "Check whether a JSON object contains all required keys.",
        "parameters": {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "keys": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["s", "keys"],
            "additionalProperties": False
        }
    },
    "json_eq": {
        "callable": json_eq,
        "description": "Check whether two JSON strings represent equal data.",
        "parameters": {
            "type": "object",
            "properties": {
                "str1": {"type": "string"},
                "str2": {"type": "string"}
            },
            "required": ["str1", "str2"],
            "additionalProperties": False
        }
    },
    "list_eq": {
        "callable": list_eq,
        "description": "Check whether two lists are equal in ordered or unordered mode. Input lists must be JSON-encoded strings.",
        "parameters": {
            "type": "object",
            "properties": {
                "list1": {
                    "type": "string",
                    "description": "JSON-encoded list, e.g. '[\"A\", \"B\"]'"
                },
                "list2": {
                    "type": "string",
                    "description": "JSON-encoded list, e.g. '[\"A\", \"B\"]'"
                },
                "mode": {
                    "type": "string",
                    "enum": ["ordered", "unordered"]
                }
            },
            "required": ["list1", "list2", "mode"],
            "additionalProperties": False
        }
    },
    "num_eq": {
        "callable": num_eq,
        "description": "Check whether two numeric values are equal within a relative tolerance.",
        "parameters": {
            "type": "object",
            "properties": {
                "val1": {"anyOf": [{"type": "number"}, {"type": "string"}]},
                "val2": {"anyOf": [{"type": "number"}, {"type": "string"}]},
                "tolerance": {"type": "number"}
            },
            "required": ["val1", "val2", "tolerance"],
            "additionalProperties": False
        }
    },
    "is_valid_xml": {
        "callable": is_valid_xml,
        "description": "Check whether a string is valid XML or XML fragment.",
        "parameters": {
            "type": "object",
            "properties": {"s": {"type": "string"}},
            "required": ["s"],
            "additionalProperties": False
        }
    },
    "xml_structure_check": {
        "callable": xml_structure_check,
        "description": "Check whether an XML string contains all required tags.",
        "parameters": {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["s", "tags"],
            "additionalProperties": False
        }
    },
    "web_search_proxy": {
        "callable": web_search_proxy,
        "description": "Search the public web and return a concise factual summary for external verification. Use only when local evidence is insufficient.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            },
            "required": ["query"],
            "additionalProperties": False
        }
    },
}

DEFAULT_EXTRA_JUDGE_TOOLS = {
    "is_valid_json",
    "json_structure_check",
    "json_eq",
    "list_eq",
    "num_eq",
    "is_valid_xml",
    "xml_structure_check",
    "is_valid_smiles",
    "smiles_eq",
    "formula_eq",
    "contains_substructure",
    "mol_prop",
    "is_isomer",
    "reaction_atom_mapping_check",
    "tanimoto_similarity",
}


# ---------------- Utility ----------------
def validate_principles(parsed_json: Dict[str, Any]) -> Tuple[bool, str]:
    """验证 JSON 是否符合两个基本 Principle 的硬性逻辑约束"""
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

    # Principle 1
    is_perfect = (cc == 1.0 and if_score == 1.0 and core_cc == 1.0)
    if ac == 1.0 and not is_perfect:
        return False, f"Principle 1 Violation: AC=1.0 but CC={cc}, IF={if_score}, CoreCC={core_cc}."
    if ac != 1.0 and is_perfect:
        return False, f"Principle 1 Violation: AC={ac} but CC=1.0, IF=1.0, CoreCC=1.0."

    # Principle 2
    applicable_fgcs = [v for _, v in fgc.items() if v in [0, 1]]
    if applicable_fgcs:
        all_fgc_1 = all(v == 1 for v in applicable_fgcs)
        if if_score == 1.0 and not all_fgc_1:
            return False, f"Principle 2 Violation: IF=1.0 but not all applicable FGCs are 1 ({fgc})."
        if if_score != 1.0 and all_fgc_1:
            return False, f"Principle 2 Violation: IF!=1.0 but all applicable FGCs are 1 ({fgc})."

    return True, "Valid"


def construct_prompt(task: Dict[str, Any], grading_schema: Dict[str, Any]) -> str:
    prompt = JUDGE_PROMPT_TEMPLATE
    prompt = prompt.replace("{question}", str(task.get('question', '')))
    prompt = prompt.replace("{answer}", str(task.get('reference_answer', '')))
    prompt = prompt.replace("{grading_schema}", json.dumps(grading_schema, ensure_ascii=False, indent=2))
    prompt = prompt.replace("{Tool_call_res}", json.dumps(task.get('API_call_res', []), ensure_ascii=False, indent=2))
    prompt = prompt.replace("{target_LLM_answer}", str(task.get('target_LLM_answer', '')))
    return prompt


def parse_json_response(response_text: str) -> Optional[Dict[str, Any]]:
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


def save_file(data: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def extract_schema_tool_names(grading_schema: Dict[str, Any]) -> List[str]:
    names = []
    for tool in grading_schema.get("tools", []):
        fn = tool.get("function")
        if fn:
            names.append(fn)
    return names


def build_chat_tool_specs(tool_names: List[str]) -> List[Dict[str, Any]]:
    specs = []
    seen = set()

    for name in tool_names:
        if name in seen or name not in TOOL_REGISTRY:
            continue
        seen.add(name)
        meta = TOOL_REGISTRY[name]
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": meta["description"],
                "parameters": meta["parameters"]
            }
        })
    return specs


def serialize_tool_result(result: Any) -> str:
    try:
        payload = json.dumps({"result": result}, ensure_ascii=False)
    except Exception:
        payload = json.dumps({"result": str(result)}, ensure_ascii=False)

    if len(payload) > MAX_TOOL_OUTPUT_CHARS:
        payload = payload[:MAX_TOOL_OUTPUT_CHARS] + "...<TRUNCATED>"
    return payload


def execute_registered_tool(tool_name: str, arguments: Dict[str, Any]) -> Any:
    if tool_name not in TOOL_REGISTRY:
        return f"ERROR: Function '{tool_name}' not registered."

    fn = TOOL_REGISTRY[tool_name]["callable"]
    try:
        return fn(**arguments)
    except TypeError as e:
        return f"ERROR: Bad arguments for '{tool_name}': {str(e)}"
    except Exception as e:
        return f"ERROR: Execution failed for '{tool_name}': {str(e)}"


def call_chat_completion_once(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Any:
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": JUDGE_MODEL,
                "messages": messages,
                "parallel_tool_calls": False,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            # 某些兼容网关支持 reasoning_effort，若不支持则回退
            try:
                return client.chat.completions.create(
                    reasoning_effort="medium",
                    **kwargs
                )
            except Exception as inner_e:
                if "reasoning_effort" not in str(inner_e):
                    raise
                return client.chat.completions.create(**kwargs)

        except Exception as e:
            wait_time = BASE_DELAY * (4 ** attempt) + random.uniform(0, 1)
            print(
                f"  [Warning] Judge call failed (Attempt {attempt + 1}/{MAX_RETRIES}). "
                f"Retrying in {wait_time:.2f}s... Error: {e}"
            )
            time.sleep(wait_time)
    return None


def extract_chat_message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("text", "output_text"):
                    txt = item.get("text")
                    if txt:
                        chunks.append(txt)
            else:
                txt = getattr(item, "text", None)
                if txt:
                    chunks.append(txt)
        return "\n".join(chunks).strip()

    return str(content).strip()


def normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
    normalized = []
    for tc in tool_calls or []:
        fn = getattr(tc, "function", None)
        normalized.append({
            "id": getattr(tc, "id", ""),
            "type": "function",
            "function": {
                "name": getattr(fn, "name", ""),
                "arguments": getattr(fn, "arguments", "") or "{}"
            }
        })
    return normalized

# ================================ Judge Loop ==================================

def run_judge_with_active_tools(task: Dict[str, Any], grading_schema: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    返回:
    - final_parsed_json
    - judge_tool_trace
    - error_reason
    """
    schema_tool_names = set(extract_schema_tool_names(grading_schema))
    base_tool_names = sorted(schema_tool_names | DEFAULT_EXTRA_JUDGE_TOOLS)

    judge_tool_trace: List[Dict[str, Any]] = []
    prompt = construct_prompt(task, grading_schema)
    last_raw_response = ""

    for eval_attempt in range(MAX_EVAL_ATTEMPTS):
        tool_names = list(base_tool_names)

        # 只在重试轮开放 web_search_proxy，省 token 且更稳
        if (not ENABLE_WEB_SEARCH_ON_RETRY_ONLY) or (eval_attempt > 0):
            if "web_search_proxy" not in tool_names:
                tool_names.append("web_search_proxy")

        chat_tools = build_chat_tool_specs(tool_names)

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a Chemical-Eval Judge. "
                    "Return ONLY one valid JSON object as the final answer. "
                    "Do NOT wrap it in markdown fences."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        round_exhausted = False

        for round_idx in range(MAX_JUDGE_TOOL_ROUNDS + 1):
            response = call_chat_completion_once(messages, chat_tools)
            if response is None:
                return None, judge_tool_trace, "API_CALL_FAILED"

            choice = response.choices[0]
            message = choice.message
            tool_calls = getattr(message, "tool_calls", None)

            if tool_calls:
                if round_idx >= MAX_JUDGE_TOOL_ROUNDS:
                    round_exhausted = True
                    last_raw_response = f"ERROR: tool rounds exceeded limit ({MAX_JUDGE_TOOL_ROUNDS})."
                    break

                assistant_tool_msg = {
                    "role": "assistant",
                    "content": extract_chat_message_text(message),
                    "tool_calls": normalize_tool_calls(tool_calls)
                }
                messages.append(assistant_tool_msg)

                for tc in tool_calls:
                    func_name = tc.function.name
                    raw_args = tc.function.arguments or ""

                    try:
                        args = json.loads(raw_args) if raw_args else {}
                    except Exception as e:
                        result = f"ERROR: Could not parse tool arguments: {str(e)} | RAW_ARGS: {raw_args}"
                        args = {"_raw": raw_args}
                    else:
                        result = execute_registered_tool(func_name, args)

                    judge_tool_trace.append({
                        "name": func_name,
                        "arguments": args,
                        "result": result
                    })

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": func_name,
                        "content": serialize_tool_result(result)
                    })

                continue

            # 最终答案
            last_raw_response = extract_chat_message_text(message)
            parsed_json = parse_json_response(last_raw_response)
            if not parsed_json:
                break

            is_valid, validation_msg = validate_principles(parsed_json)
            if is_valid:
                return parsed_json, judge_tool_trace, ""
            else:
                last_raw_response = f"CONSTRAINT_ERROR: {validation_msg} | RAW OUTPUT: {last_raw_response}"
                break

        if round_exhausted:
            prompt += (
                f"\n\n[RETRY NOTICE] Your previous attempt exceeded the tool-call round budget "
                f"({MAX_JUDGE_TOOL_ROUNDS}). Use fewer tools and output the final JSON directly once sufficient evidence is available."
            )
        else:
            prompt += (
                f"\n\n[RETRY NOTICE] Your previous attempt did not return a valid final JSON satisfying all grading principles. "
                f"Error detail: {last_raw_response}. Please fix and return only the final JSON object."
            )

    return None, judge_tool_trace, f"FINAL_FAILURE | {last_raw_response}"

# ================================ Main ========================================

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

    schema_dict: Dict[Any, Dict[Any, Dict[str, Any]]] = {}
    for s_item in schema_data:
        s_id = s_item.get("id")
        if s_id is None:
            continue
        schema_dict[s_id] = {}
        for s_task in s_item.get("task_family", []):
            s_level = s_task.get("level")
            if s_level is not None:
                schema_dict[s_id][s_level] = s_task.get("grading_schema", {})

    total_items = len(data)
    print(f"Starting Judge Phase with active tool calling. Total Families: {total_items}")

    for idx, item in enumerate(data):
        item_id = item.get("id", "Unknown")
        task_family = item.get("task_family", [])

        all_tasks_judged = all(
            "judge_result" in task and isinstance(task.get("judge_result"), dict)
            and task.get("judge_result", {}).get("scores") is not None
            for task in task_family
        )

        if all_tasks_judged and len(task_family) > 0:
            print(f"Skipping Item {idx + 1}/{total_items} (ID: {item_id}) - Already fully evaluated.")
            continue

        print(f"\nProcessing Item {idx + 1}/{total_items} (ID: {item_id})...")

        for task in task_family:
            level = task.get("level")

            if isinstance(task.get("judge_result"), dict) and task["judge_result"].get("scores") is not None:
                continue

            print(f"  -> Judging Level {level}...")
            grading_schema = schema_dict.get(item_id, {}).get(level, {})
            if not grading_schema:
                print(f"     [Warning] Full grading schema not found for ID {item_id}, Level {level}. Using empty dict.")

            final_parsed_json, judge_tool_trace, error_reason = run_judge_with_active_tools(task, grading_schema)

            if final_parsed_json is not None:
                task["judge_result"] = final_parsed_json
                task["judge_tool_trace"] = judge_tool_trace
                print(f"     [Success] Score recorded. Extra judge tool calls: {len(judge_tool_trace)}")
            else:
                print(f"     [Error] Validation failed. Saving error tag.")
                task["judge_result"] = {
                    "reasoning": error_reason,
                    "scores": None
                }
                task["judge_tool_trace"] = judge_tool_trace

            save_file(data)

    print(f"\nJudge complete. All results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()