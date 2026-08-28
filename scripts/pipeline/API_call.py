import json
import re
from typing import Any, List

from tool_API import *
from tool_API import _try_repair_json

INPUT_FILE = 'judge_res/group2/target_LLM_answer_group2.json'
OUTPUT_FILE = 'judge_res/group2/API_call_res.json'
SCHEMA_FILE = 'schema/schema_results_patched.json'


def resolve_complex_arg(arg_str: str, answer_raw: str, answer_parsed: Any, tool_call_res: List[Any]) -> Any:
    """
    解析复杂的参数路径，支持多层嵌套访问 (Dict key, List index, XML tag).
    """
    # 1. 处理工具调用依赖 tool_call_res[n]
    if arg_str.startswith("tool_call_res"):
        match = re.match(r"tool_call_res\[(\d+)\]", arg_str)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < len(tool_call_res):
                return tool_call_res[idx]

            # 如果列表为空，直接返回空字符串
            if not tool_call_res:
                return answer_raw

            # 尝试从 idx 向下寻找第一个存在的索引
            # 例如请求 [3]，但只有长度2，则尝试 2(若越界)->1->0
            start_idx = min(idx, len(tool_call_res) - 1)
            if start_idx >= 0:
                return tool_call_res[start_idx]

        # 兜底：如果完全无法匹配
        return ""

    # 2. 处理完全的 answer 引用
    if arg_str == "answer":
        return answer_raw

    # 3. 处理基于 answer 的路径访问
    # 策略：洋葱剥皮式访问。保留 last_valid_val。一旦某一层剥不开（KeyError/IndexError），
    # 立即停止并返回手中的 last_valid_val。
    if arg_str.startswith("answer"):
        # 初始化当前值和“上一层已知的有效值”
        # 如果 answer_parsed 为 None（JSON解析失败），初始有效值设为原始字符串，以便进行后续的正则/XML处理
        current_val = answer_parsed if answer_parsed is not None else answer_raw
        last_valid_val = current_val

        # 正则表达式解释：
        # \['([^']*)'\]  -> 匹配 ['key']
        # \["([^"]*)"\]  -> 匹配 ["key"]
        # \[(\d+)\]      -> 匹配 [0]
        # \[<([^>]*)>\]  -> 匹配 [<TAG>]
        pattern = re.compile(r"\[(?:'([^']*)'|\"([^\"]*)\"|(\d+)|<([^>]*)>)\]")

        # 找到所有路径节点
        path_steps = pattern.findall(arg_str)

        # 如果没有匹配到路径，说明格式不对（例如 answer.key 这种不支持的写法）
        if not path_steps:
            return answer_raw

        # 遍历路径
        for i, (single_quote_key, double_quote_key, list_idx, xml_tag) in enumerate(path_steps):
            next_val = None
            success = False

            try:
                if single_quote_key or double_quote_key:
                    # 字典键访问
                    key = single_quote_key if single_quote_key else double_quote_key
                    if isinstance(current_val, dict):
                        res = current_val.get(key)
                        if res is not None:
                            next_val = res
                            success = True

                elif list_idx:
                    # 列表索引访问
                    idx = int(list_idx)
                    if isinstance(current_val, list):
                        if 0 <= idx < len(current_val):
                            next_val = current_val[idx]
                            success = True

                elif xml_tag:
                    # XML 标签提取
                    # 这是一个特殊情况，它通常作用于当前值的字符串表示上
                    val_str = str(current_val) if current_val is not None else answer_raw
                    # 如果是第一个路径节点且 parse 失败，回退到原始字符串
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

    # 4. 既不是 answer 也不是 tool_call_res，视为字面量（字符串）
    return arg_str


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
        print(f"Error: Input file '{schema_file}' not found.")
        return

    # 【核心修改 1】：构建 Schema 查找映射表
    # 格式为: schema_dict[item_id][level] = tools_list
    schema_dict = {}
    for s_item in schemas:
        s_id = s_item.get("id")
        schema_dict[s_id] = {}

        # 提取 schema 文件中的 task_family
        s_tasks = s_item.get("task_family", [])
        for s_task in s_tasks:
            lvl = s_task.get("level")
            # 提取对应 grading_schema 下的 tools
            tools = s_task.get("grading_schema", {}).get("tools", [])
            schema_dict[s_id][lvl] = tools

    processed_data = []

    for item in data:
        item_id = item.get("id", "Unknown ID")

        # 构建外层保留的字段
        new_item = {
            "id": item_id,
            "chemical_difficulty": item.get("chemical_difficulty", "Unknown"),
            "task_family": []
        }

        task_family = item.get("task_family", [])

        # 遍历 task_family 下的每一个子问题
        for task in task_family:
            level = task.get("level")
            question = task.get("question")
            reference_answer = task.get("reference_answer")
            target_LLM_answer = task.get("target_LLM_answer", "")

            # 【核心修改 2】：从映射表中获取为当前 ID 和 Level 设定的 tools
            # 如果没找到，默认返回空列表 []
            tools = schema_dict.get(item_id, {}).get(level, [])

            api_call_res = []
            tool_call_res = []

            if tools:
                # 尝试解析 answer，用于后续复杂参数提取
                try:
                    answer_parsed = json.loads(_try_repair_json(target_LLM_answer))
                except:
                    answer_parsed = None

                for tool in tools:
                    func_name = tool.get("function")
                    args_templates = tool.get("args", [])

                    resolved_args = []

                    for arg in args_templates:
                        if isinstance(arg, str):
                            # resolve answer references
                            val = resolve_complex_arg(arg, target_LLM_answer, answer_parsed, tool_call_res)

                            # 检查解析结果是否是 ERROR 字符串
                            if isinstance(val, str) and val.startswith("ERROR:"):
                                resolved_args.append(val)
                                break
                            else:
                                resolved_args.append(val)
                        else:
                            # Non-string args (lists, numbers, etc.) passed as is
                            resolved_args.append(arg)

                    # Execute function
                    try:
                        if func_name in globals():
                            func = globals()[func_name]
                            result = func(*resolved_args)
                        else:
                            result = f"ERROR: Function '{func_name}' not found."
                    except Exception as e:
                        result = f"ERROR: Execution failed: {str(e)}"

                    tool_call_res.append(result)

                    # Format for output
                    api_call_res.append({
                        "function": func_name,
                        "args": resolved_args,
                        "result": result
                    })

            # 构建内层保留的字段并附带 API 结果
            new_task = {
                "level": level,
                "question": question,
                "reference_answer": reference_answer,
                "target_LLM_answer": target_LLM_answer,
                "API_call_res": api_call_res
            }
            new_item["task_family"].append(new_task)

        processed_data.append(new_item)

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=4, ensure_ascii=False)
        print(f"Successfully processed {len(processed_data)} items to '{output_file}'.")
    except Exception as e:
        print(f"Error writing to output file: {str(e)}")


if __name__ == "__main__":
    process_json(INPUT_FILE, OUTPUT_FILE, SCHEMA_FILE)