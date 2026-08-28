import json
import re
from typing import Any, List, Dict

from tool_API import *
from tool_API import _try_repair_json

INPUT_FILE = 'judge_res/ChemDFM-R-AOCD/target_LLM_answer_ChemDFM-R_AOCD.json'
OUTPUT_FILE = 'judge_res/ChemDFM-R-AOCD/API_call_res_AOCD.json'
SCHEMA_FILE = 'schema/schema_results_patched.json'


def resolve_complex_arg(arg_str: str, answer_raw: str, answer_parsed: Any, tool_call_res: List[Any]) -> Any:
    """
    解析复杂的参数路径，支持:
    - answer
    - answer['key']
    - answer["key"]
    - answer[0]
    - answer[<TAG>]
    - tool_call_res[n]
    """
    # 1) tool_call_res[n]
    if arg_str.startswith("tool_call_res"):
        match = re.match(r"tool_call_res\[(\d+)\]", arg_str)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < len(tool_call_res):
                return tool_call_res[idx]

            if not tool_call_res:
                return answer_raw

            start_idx = min(idx, len(tool_call_res) - 1)
            if start_idx >= 0:
                return tool_call_res[start_idx]

        return ""

    # 2) 完整 answer
    if arg_str == "answer":
        return answer_raw

    # 3) answer[...] 路径访问
    if arg_str.startswith("answer"):
        current_val = answer_parsed if answer_parsed is not None else answer_raw
        last_valid_val = current_val

        pattern = re.compile(r"\[(?:'([^']*)'|\"([^\"]*)\"|(\d+)|<([^>]*)>)\]")
        path_steps = pattern.findall(arg_str)

        if not path_steps:
            return answer_raw

        for i, (single_quote_key, double_quote_key, list_idx, xml_tag) in enumerate(path_steps):
            next_val = None
            success = False

            try:
                if single_quote_key or double_quote_key:
                    key = single_quote_key if single_quote_key else double_quote_key
                    if isinstance(current_val, dict):
                        if key in current_val:
                            next_val = current_val[key]
                            success = True

                elif list_idx:
                    idx = int(list_idx)
                    if isinstance(current_val, list) and 0 <= idx < len(current_val):
                        next_val = current_val[idx]
                        success = True

                elif xml_tag:
                    val_str = str(current_val) if current_val is not None else answer_raw
                    if i == 0 and answer_parsed is None:
                        val_str = answer_raw

                    tag_match = re.search(f"<{xml_tag}>(.*?)</{xml_tag}>", val_str, re.DOTALL)
                    if tag_match:
                        next_val = tag_match.group(1).strip()
                        success = True

            except Exception:
                success = False

            if success:
                current_val = next_val
                last_valid_val = current_val
            else:
                break

        return last_valid_val if last_valid_val is not None else answer_raw

    # 4) 字面量
    return arg_str


def get_candidates_from_task(task: Dict[str, Any]) -> Dict[str, str]:
    """
    适配 AOCD 当前数据结构:
    优先读 aocd_candidates，其次读 target_LLM_answer_free/shell，最后回退到 target_LLM_answer
    """
    candidates = {}

    if isinstance(task.get("aocd_candidates"), dict):
        for k, v in task["aocd_candidates"].items():
            if isinstance(v, str):
                candidates[k] = v

    if "free" not in candidates and isinstance(task.get("target_LLM_answer_free"), str):
        candidates["free"] = task["target_LLM_answer_free"]

    if "shell" not in candidates and isinstance(task.get("target_LLM_answer_shell"), str):
        candidates["shell"] = task["target_LLM_answer_shell"]

    if not candidates:
        candidates["free"] = task.get("target_LLM_answer", "")

    return candidates


def run_tools_for_single_answer(answer_raw: str, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    对单个候选答案执行 schema tools
    """
    api_call_res = []
    tool_call_res = []

    try:
        answer_parsed = json.loads(_try_repair_json(answer_raw))
    except Exception:
        answer_parsed = None

    for tool in tools:
        func_name = tool.get("function")
        args_templates = tool.get("args", [])

        resolved_args = []
        for arg in args_templates:
            if isinstance(arg, str):
                val = resolve_complex_arg(arg, answer_raw, answer_parsed, tool_call_res)
                resolved_args.append(val)
            else:
                resolved_args.append(arg)

        try:
            if func_name in globals():
                func = globals()[func_name]
                result = func(*resolved_args)
            else:
                result = f"ERROR: Function '{func_name}' not found."
        except Exception as e:
            result = f"ERROR: Execution failed: {str(e)}"

        tool_call_res.append(result)
        api_call_res.append({
            "function": func_name,
            "args": resolved_args,
            "result": result
        })

    return api_call_res


def process_json(input_file: str, output_file: str, schema_file: str):
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from '{input_file}'.")
        return

    try:
        with open(schema_file, 'r', encoding='utf-8') as s:
            schemas = json.load(s)
    except FileNotFoundError:
        print(f"Error: Schema file '{schema_file}' not found.")
        return

    # schema_dict[item_id][level] = tools_list
    schema_dict = {}
    for s_item in schemas:
        s_id = s_item.get("id")
        schema_dict[s_id] = {}

        for s_task in s_item.get("task_family", []):
            lvl = s_task.get("level")
            tools = s_task.get("grading_schema", {}).get("tools", [])
            schema_dict[s_id][lvl] = tools

    processed_data = []

    for item in data:
        item_id = item.get("id", "Unknown ID")

        new_item = {
            "id": item_id,
            "chemical_difficulty": item.get("chemical_difficulty", "Unknown"),
            "task_family": []
        }

        for task in item.get("task_family", []):
            level = task.get("level")
            question = task.get("question")
            reference_answer = task.get("reference_answer")

            tools = schema_dict.get(item_id, {}).get(level, [])
            candidates = get_candidates_from_task(task)

            api_call_res_candidates = {}
            for cand_name, cand_answer in candidates.items():
                if tools:
                    api_call_res_candidates[cand_name] = run_tools_for_single_answer(cand_answer, tools)
                else:
                    api_call_res_candidates[cand_name] = []

            new_task = {
                "level": level,
                "question": question,
                "reference_answer": reference_answer,

                # 保留 AOCD 关键字段
                "target_LLM_answer": task.get("target_LLM_answer", task.get("target_LLM_answer_free", "")),
                "target_LLM_answer_free": task.get("target_LLM_answer_free", candidates.get("free", "")),
                "target_LLM_answer_shell": task.get("target_LLM_answer_shell", candidates.get("shell", "")),
                "aocd_candidates": candidates,
                "aocd_shell_status": task.get("aocd_shell_status"),
                "aocd_shell_meta": task.get("aocd_shell_meta"),
                "aocd_metrics": task.get("aocd_metrics"),
                "debug_raw_output": task.get("debug_raw_output"),
                "debug_raw_output_free": task.get("debug_raw_output_free"),
                "debug_raw_output_shell": task.get("debug_raw_output_shell"),

                # 新结构
                "API_call_res_candidates": api_call_res_candidates,

                # 兼容旧结构：默认 free
                "API_call_res": api_call_res_candidates.get("free", [])
            }

            new_item["task_family"].append(new_task)

        processed_data.append(new_item)

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        print(f"Successfully processed {len(processed_data)} items to '{output_file}'.")
    except Exception as e:
        print(f"Error writing to output file: {str(e)}")


if __name__ == "__main__":
    process_json(INPUT_FILE, OUTPUT_FILE, SCHEMA_FILE)