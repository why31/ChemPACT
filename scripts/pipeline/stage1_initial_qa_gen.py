import json
import os
import random
import time
import httpx
from typing import Dict, Any, List

from openai import OpenAI

# ---------------- 配置部分 (CONFIGURATION) ----------------
INPUT_FILE = 'meta_prompt/meta_prompt_batch6_860_999.json'  # 输入文件
OUTPUT_FILE = 'init_qa/init_qa_batch6_860_999.json'  # 结果输出文件
LOG_FILE = 'meta_prompt/meta_prompt_logs.json'  # 日志文件 (记录错误或原始响应)
MODEL = 'gemini-3.1-pro-preview'  # 请替换为你实际使用的模型名称 (e.g., 'gpt-5.4', 'gemini-3.1-pro-preview')

# API 重试配置
MAX_RETRIES = 3
BASE_DELAY = 4

limits = httpx.Limits(max_keepalive_connections=20, max_connections=100, keepalive_expiry=60.0)

# 2. 依然保持超长的读取超时时间
custom_timeout = httpx.Timeout(
    connect=20.0,
    read=600.0,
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
# 注意：如果你使用的是第三方中转或本地模型，请正确设置 base_url
API_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("CHEMPACT_API_KEY")
if not API_KEY:
    raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
    http_client=custom_http_client
)


# ---------------- 提示词构建 (PROMPT) ----------------
# 这里定义如何向 LLM 提问。
# 关键：要求 LLM 返回 JSON 格式。
def construct_prompt(meta_prompt_content: str) -> str:
    return meta_prompt_content


# ---------------- 工具函数 (UTILITY FUNCTIONS) ----------------

def call_api_with_retry(prompt: str) -> str:
    """带有指数退避重试机制的 API 调用函数 (流式请求保活版本)"""
    for attempt in range(MAX_RETRIES):
        try:
            full_response = ""

            # 发起流式请求 (注意新增了 stream=True 参数)
            if "gpt" not in MODEL:
                response_stream = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    stream=True  # 开启流式输出
                )
            else:
                response_stream = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    reasoning_effort="medium",
                    temperature=0.7,
                    stream=True  # 开启流式输出
                )

            # 迭代接收数据块并拼接
            for chunk in response_stream:
                # 检查 choices 列表是否为空 (有时 API 会返回空块)
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    # 提取 content 并拼接到完整字符串中
                    if delta and delta.content:
                        full_response += delta.content

            # 如果成功接收完所有流数据，返回完整结果
            if full_response:
                return full_response
            else:
                raise ValueError("Received empty response from stream.")

        except Exception as e:
            wait_time = BASE_DELAY * (4 ** attempt) + random.uniform(0, 1)
            print(
                f"  [Warning] API call failed (Attempt {attempt + 1}/{MAX_RETRIES}). Retrying in {wait_time:.2f}s... Error: {e}")
            time.sleep(wait_time)

    return None  # 重试耗尽返回 None


def parse_json_response(response_text: str) -> Dict[str, Any]:
    """
    鲁棒解析 JSON：
    1. 尝试直接解析
    2. 尝试提取 Markdown 代码块 (```json ... ```)
    3. 尝试提取首尾大括号 {...}
    """
    if not response_text:
        return None

    try:
        # 1. 直接解析
        return json.loads(response_text)
    except json.JSONDecodeError:
        # 2. 尝试清洗 Markdown
        if "```" in response_text:
            try:
                # 寻找 ```json 或 仅仅是 ```
                start_marker = "```json" if "```json" in response_text else "```"
                start = response_text.find(start_marker) + len(start_marker)
                end = response_text.find("```", start)
                if end == -1:  # 如果找不到结尾，尝试取到最后
                    json_str = response_text[start:].strip()
                else:
                    json_str = response_text[start:end].strip()
                return json.loads(json_str)
            except:
                pass

        # 3. 暴力寻找第一个 '{' 和最后一个 '}'
        try:
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(response_text[start:end])
        except:
            pass

    return None


def save_files(results: List[Dict], logs: Dict):
    """保存结果到文件"""
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        # 将日志 Map 转为 List 保存
        log_list = list(logs.values())
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(log_list, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error saving files: {e}")


# ---------------- 主逻辑 (MAIN PROCESS) ----------------

def process_data():
    # 1. 读取输入数据
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
    except Exception as e:
        print(f"Error reading {INPUT_FILE}: {e}")
        return

    # 2. 初始化/加载历史进度 (断点续传)
    valid_results = []
    processed_ids = set()  # 用于记录已经成功处理并保存的ID

    log_map = {}

    # 加载已存在的成功结果
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                valid_results = json.load(f)
                processed_ids = {item['id'] for item in valid_results if 'id' in item}
        except:
            pass

    # 加载日志 (可选：如果想跳过失败的条目也可以加载日志)
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                existing_logs = json.load(f)
                for item in existing_logs:
                    if 'id' in item:
                        log_map[item['id']] = item
        except:
            pass

    total_count = len(raw_data)
    print(f"Starting processing. Total items: {total_count}. Already processed: {len(processed_ids)}.")

    # 3. 循环处理
    for index, item in enumerate(raw_data):
        item_id = item.get('id')
        meta_prompt = item.get('meta_prompt')

        # 如果没有 ID 或 meta_prompt，跳过
        if item_id is None or not meta_prompt:
            print(f"Skipping item at index {index}: Missing ID or meta_prompt.")
            continue

        # 如果已经处理过，跳过
        if item_id in processed_ids:
            continue

        print(f"Processing item {index + 1}/{total_count} (ID: {item_id})...")

        # 构造 Prompt
        prompt = construct_prompt(meta_prompt)

        # 调用 API
        llm_response = call_api_with_retry(prompt)

        # 记录原始响应用于调试
        log_entry = item.copy()
        log_entry['raw_llm_response'] = llm_response

        if llm_response is None:
            print(f"  [Error] API Call Failed for ID {item_id}. Quit.")
            log_entry['status'] = "API_FAIL"
            log_map[item_id] = log_entry
            os._exit(1)
            continue

        # 解析 JSON
        parsed_json = parse_json_response(llm_response)

        if not parsed_json or not isinstance(parsed_json, dict):
            print(f"  [Error] JSON Parse Failed for ID {item_id}.")
            log_entry['status'] = "PARSE_FAIL"
            log_map[item_id] = log_entry
            continue

        # ---------------- 关键步骤：注入 ID ----------------
        # 无论 LLM 返回什么 JSON，强制添加/覆盖 id 字段，确保与原文件一致
        parsed_json['id'] = item_id

        # 将结果加入成功列表
        valid_results.append(parsed_json)
        processed_ids.add(item_id)

        log_entry['status'] = "SUCCESS"
        log_map[item_id] = log_entry

        print(f"  [Success] ID {item_id} processed.")

        # 每处理 10 条保存一次 (防止程序崩溃丢失数据)
        if len(valid_results) % 1 == 0:
            save_files(valid_results, log_map)

    # 最终保存
    save_files(valid_results, log_map)
    print(f"Processing complete. Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_data()