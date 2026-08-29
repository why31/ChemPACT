import json
import os
import random
import re
import sys
import time
import traceback
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
from openai import OpenAI

# =========================
# 全局配置区域
# =========================

MODEL_NAME = "claude-sonnet-4-6"
INPUT_FILE = os.getenv("CHEMPACT_INPUT_FILE", "data/benchmark/chempact_benchmark.json")

# 若留空，则自动生成：target_LLM_answer_<模型名>.json
OUTPUT_FILE = ""

# 若留空，则自动生成：<OUTPUT_FILE>.workdir
WORK_DIR = ""

# OpenAI / 兼容 OpenAI 协议的服务
OPENAI_BASE_URL = os.getenv("CHEMPACT_API_BASE_URL", "https://api.openai.com/v1")
OPENAI_API_KEY = os.getenv("CHEMPACT_API_KEY", "")

SYSTEM_PROMPT = "You are a helpful assistant."

# 生成参数
TEMPERATURE = 0.7

# 建议开启流式；本文件默认使用原始 SSE 读取，避免 SDK 吃掉 data: [DONE]
USE_STREAM = True
RAW_SSE_STREAM = True

# 若短 prompt 使用非流式，可避免极短流式回复被第三方网关切碎的问题。
# 注意：这不修改 prompt 内容，只改变传输方式。
FALLBACK_TO_NON_STREAM_FOR_SHORT_PROMPT = True
SHORT_PROMPT_NON_STREAM_CHAR_LIMIT = 120

REASONING_EFFORT = "medium"   # 对部分 GPT 模型可用；不支持时会自动回退
MAX_TOKENS = 2048

# 重试策略
MAX_RETRIES = 3

# 普通短时故障：快速恢复
FAST_RETRY_DELAYS = [4.0, 12.0, 30.0, 60.0]

# 明确 Cloudflare 524 / retry_after=120 时：尊重 120 秒级别
MIN_524_BACKOFF = 120.0
MAX_RETRY_WAIT = 300.0

# 空回复耗尽后的 API 健康检查
EMPTY_RESPONSE_HEALTHCHECK_PROMPT = "Say TEST OK only."

# 单条任务重试耗尽后是否退出整个程序。
# 你当前的设计是防止中转 API 整体失效时跑完整个数据集，因此默认 True。
EXIT_ON_TASK_API_FAILURE = True

# 保存策略
SAVE_EVERY = 1                # 每处理多少条任务，刷新一次最终输出
WRITE_DEBUG_FIELDS = True     # 是否写入调试字段

REQUEST_TIMEOUT_CONNECT = 20.0
REQUEST_TIMEOUT_READ = 600.0
REQUEST_TIMEOUT_WRITE = 20.0
REQUEST_TIMEOUT_POOL = 20.0

# =========================


def sanitize_filename_component(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return "unknown_model"
    s = s.replace("/", "_").replace("\\", "_").replace(":", "_")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-zA-Z0-9._\-一-龥]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("._")
    return s or "unknown_model"


def resolve_output_file() -> str:
    if str(OUTPUT_FILE).strip():
        return str(OUTPUT_FILE).strip()
    model_part = sanitize_filename_component(MODEL_NAME)
    return f"target_LLM_answer_{model_part}.json"


def resolve_work_dir(output_file: str) -> str:
    if str(WORK_DIR).strip():
        return str(WORK_DIR).strip()
    return f"{output_file}.workdir"


OUTPUT_FILE_RESOLVED = resolve_output_file()
WORK_DIR_RESOLVED = resolve_work_dir(OUTPUT_FILE_RESOLVED)
LOG_FILE = str(Path(WORK_DIR_RESOLVED) / "api_logs.jsonl")
RESULTS_JSONL = str(Path(WORK_DIR_RESOLVED) / "results.jsonl")


def log_console(level: str, message: str, exc: Optional[BaseException] = None) -> None:
    prefix = f"[{level}]"
    print(
        f"{prefix} {message}",
        file=sys.stderr if level in {"ERROR", "WARN"} else sys.stdout,
        flush=True,
    )
    if exc is not None:
        print(
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            file=sys.stderr,
            flush=True,
        )


def ensure_dirs() -> None:
    Path(WORK_DIR_RESOLVED).mkdir(parents=True, exist_ok=True)


class EmptyResponseError(RuntimeError):
    """API 调用成功但返回内容为空。"""
    pass


class IncompleteStreamError(RuntimeError):
    """流式响应未正常结束，可能只收到半截内容。"""
    pass


class GatewayStatusError(RuntimeError):
    """
    httpx 原始 SSE 模式下的 HTTP 状态码异常。
    自定义该异常是为了稳定解析 status_code、headers、body_text、retry_after。
    """

    def __init__(
        self,
        status_code: int,
        body_text: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.status_code = int(status_code)
        self.body_text = str(body_text or "")
        self.headers = headers or {}
        super().__init__(
            f"HTTP status {self.status_code}: {self.body_text[:1000]}"
        )


def build_http_client() -> httpx.Client:
    limits = httpx.Limits(
        max_keepalive_connections=20,
        max_connections=100,
        keepalive_expiry=60.0,
    )
    timeout = httpx.Timeout(
        connect=REQUEST_TIMEOUT_CONNECT,
        read=REQUEST_TIMEOUT_READ,
        write=REQUEST_TIMEOUT_WRITE,
        pool=REQUEST_TIMEOUT_POOL,
    )
    transport = httpx.HTTPTransport(
        retries=3,
        limits=limits,
    )
    return httpx.Client(
        timeout=timeout,
        transport=transport,
    )


HTTP_CLIENT = build_http_client()
CLIENT = OpenAI(
    api_key=OPENAI_API_KEY,
    http_client=HTTP_CLIENT,
    base_url=OPENAI_BASE_URL,
)


def construct_prompt(question: str) -> str:
    """
    不修改 prompt。
    不追加结束标记，不改变原始问题内容，以免影响评测公平性。
    """
    return str(question or "")


def build_messages(prompt: str) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if str(SYSTEM_PROMPT).strip():
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_chat_payload(
    prompt: str,
    stream: bool,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": build_messages(prompt),
        "temperature": TEMPERATURE,
        "stream": stream,
    }

    if include_max_tokens and MAX_TOKENS:
        payload["max_tokens"] = MAX_TOKENS

    if include_reasoning_effort and "gpt" in MODEL_NAME.lower() and REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT

    return payload


def create_chat_completion(
    prompt: str,
    stream: bool,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> Any:
    kwargs = build_chat_payload(
        prompt=prompt,
        stream=stream,
        include_reasoning_effort=include_reasoning_effort,
        include_max_tokens=include_max_tokens,
    )
    return CLIENT.chat.completions.create(**kwargs)


def extract_text_from_mapping_content(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text:
                    chunks.append(str(text))
            else:
                text = getattr(part, "text", None)
                if text:
                    chunks.append(str(text))
        return "".join(chunks)

    return ""


def extract_text_from_nonstream_response(resp: Any) -> str:
    try:
        if resp and getattr(resp, "choices", None):
            choice = resp.choices[0]
            msg = getattr(choice, "message", None)
            content = getattr(msg, "content", None)
            return extract_text_from_mapping_content(content)
    except Exception:
        pass
    return ""


def extract_delta_text(delta: Any) -> str:
    if delta is None:
        return ""

    content = getattr(delta, "content", None)
    if content is not None:
        return extract_text_from_mapping_content(content)

    text = getattr(delta, "text", None)
    if text:
        return str(text)

    return ""


def extract_delta_text_from_dict(delta: Any) -> str:
    if not isinstance(delta, dict):
        return ""

    if "content" in delta:
        return extract_text_from_mapping_content(delta.get("content"))

    if "text" in delta:
        return str(delta.get("text") or "")

    return ""


def call_api_once_nonstream(
    prompt: str,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> str:
    resp = create_chat_completion(
        prompt,
        stream=False,
        include_reasoning_effort=include_reasoning_effort,
        include_max_tokens=include_max_tokens,
    )
    return extract_text_from_nonstream_response(resp)


def call_api_once_sdk_stream(
    prompt: str,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> str:
    """
    SDK 流式备用模式。
    注意：部分第三方网关不返回 finish_reason，因此默认推荐 RAW_SSE_STREAM=True。
    """
    chunks: List[str] = []
    finish_reason = None
    got_any_choice = False

    try:
        stream_obj = create_chat_completion(
            prompt,
            stream=True,
            include_reasoning_effort=include_reasoning_effort,
            include_max_tokens=include_max_tokens,
        )

        for chunk in stream_obj:
            if not chunk or not getattr(chunk, "choices", None):
                continue

            choice = chunk.choices[0]
            got_any_choice = True

            delta = getattr(choice, "delta", None)
            piece = extract_delta_text(delta)
            if piece:
                chunks.append(piece)

            current_finish_reason = getattr(choice, "finish_reason", None)
            if current_finish_reason:
                finish_reason = current_finish_reason

    except Exception as exc:
        partial = "".join(chunks)
        raise IncompleteStreamError(
            f"SDK 流式响应读取异常，已收到部分内容长度={len(partial)}，"
            f"partial={partial[:200]!r}"
        ) from exc

    full_response = "".join(chunks)

    if not got_any_choice:
        raise EmptyResponseError("SDK 流式响应没有收到任何 choices。")

    if finish_reason == "length":
        raise IncompleteStreamError(
            f"SDK 流式响应因 max_tokens 限制被截断。"
            f"partial={full_response[:200]!r}"
        )

    if finish_reason is not None and finish_reason not in {"stop", "tool_calls", "content_filter"}:
        raise IncompleteStreamError(
            f"SDK 流式响应异常结束，finish_reason={finish_reason!r}，"
            f"partial={full_response[:200]!r}"
        )

    # 不再强制要求 finish_reason。
    # 原因：第三方兼容网关可能发了 data: [DONE]，但 SDK 层拿不到 DONE，也不给 finish_reason。
    if str(full_response).strip() == "":
        raise EmptyResponseError("SDK 流式响应结束，但内容为空。")

    return full_response


def call_api_once_raw_sse_stream(
    prompt: str,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> str:
    """
    使用 httpx 直接读取原始 SSE。
    不依赖 SDK 暴露 finish_reason，而是检查底层 data: [DONE]。
    不修改 prompt。
    """
    url = str(OPENAI_BASE_URL).rstrip("/") + "/chat/completions"

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    payload = build_chat_payload(
        prompt=prompt,
        stream=True,
        include_reasoning_effort=include_reasoning_effort,
        include_max_tokens=include_max_tokens,
    )

    chunks: List[str] = []
    finish_reason = None
    saw_done = False
    saw_any_json_event = False

    def handle_sse_data(data: str) -> None:
        nonlocal finish_reason, saw_done, saw_any_json_event

        data = str(data or "").strip()
        if not data:
            return

        if data == "[DONE]":
            saw_done = True
            return

        try:
            obj = json.loads(data)
        except Exception as exc:
            raise IncompleteStreamError(
                f"SSE data 不是合法 JSON：{data[:200]!r}"
            ) from exc

        saw_any_json_event = True

        if isinstance(obj, dict) and obj.get("error"):
            raise RuntimeError(f"API stream error: {obj.get('error')}")

        choices = obj.get("choices") if isinstance(obj, dict) else None
        if not choices:
            return

        for choice in choices:
            if not isinstance(choice, dict):
                continue

            delta = choice.get("delta")
            piece = extract_delta_text_from_dict(delta)
            if piece:
                chunks.append(piece)

            current_finish_reason = choice.get("finish_reason")
            if current_finish_reason:
                finish_reason = current_finish_reason

    event_data_lines: List[str] = []

    try:
        with HTTP_CLIENT.stream(
            "POST",
            url,
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                try:
                    body_bytes = resp.read()
                    body_text = body_bytes.decode("utf-8", errors="replace")
                except Exception:
                    body_text = ""
                raise GatewayStatusError(
                    status_code=resp.status_code,
                    body_text=body_text,
                    headers=dict(resp.headers),
                )

            for line in resp.iter_lines():
                if line is None:
                    continue

                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")

                line = str(line)

                # SSE event 分隔符：空行代表一个 event 结束
                if line == "":
                    if event_data_lines:
                        handle_sse_data("\n".join(event_data_lines))
                        event_data_lines = []
                    continue

                # SSE comment / heartbeat，例如 ": ping"
                if line.startswith(":"):
                    continue

                if line.startswith("data:"):
                    event_data_lines.append(line[len("data:"):].lstrip())
                    continue

                # event:, id:, retry: 等字段此处不需要处理
                continue

            # 如果连接结束前最后一个 event 没有空行，也尝试处理
            if event_data_lines:
                handle_sse_data("\n".join(event_data_lines))

    except GatewayStatusError:
        raise

    except IncompleteStreamError:
        raise

    except Exception as exc:
        partial = "".join(chunks)
        raise IncompleteStreamError(
            f"原始 SSE 流式读取异常，已收到部分内容长度={len(partial)}，"
            f"partial={partial[:200]!r}"
        ) from exc

    full_response = "".join(chunks)

    if not saw_any_json_event and not saw_done:
        raise EmptyResponseError("原始 SSE 没有收到任何有效事件。")

    # 关键：用 data: [DONE] 判断底层 SSE 是否完整结束
    if not saw_done:
        raise IncompleteStreamError(
            f"原始 SSE 未收到 data: [DONE]，流式响应可能被中途截断。"
            f"partial={full_response[:200]!r}"
        )

    if finish_reason == "length":
        raise IncompleteStreamError(
            f"流式响应因 max_tokens 限制被截断。"
            f"partial={full_response[:200]!r}"
        )

    if str(full_response).strip() == "":
        raise EmptyResponseError("原始 SSE 正常结束，但内容为空。")

    return full_response


def should_use_nonstream_for_prompt(prompt: str, force_non_stream: bool = False) -> bool:
    if force_non_stream:
        return True

    if not USE_STREAM:
        return True

    if FALLBACK_TO_NON_STREAM_FOR_SHORT_PROMPT:
        if len(str(prompt or "").strip()) <= SHORT_PROMPT_NON_STREAM_CHAR_LIMIT:
            return True

    return False


def call_api_once(
    prompt: str,
    force_non_stream: bool = False,
    include_reasoning_effort: bool = True,
    include_max_tokens: bool = True,
) -> str:
    if should_use_nonstream_for_prompt(prompt, force_non_stream=force_non_stream):
        return call_api_once_nonstream(
            prompt,
            include_reasoning_effort=include_reasoning_effort,
            include_max_tokens=include_max_tokens,
        )

    if RAW_SSE_STREAM:
        return call_api_once_raw_sse_stream(
            prompt,
            include_reasoning_effort=include_reasoning_effort,
            include_max_tokens=include_max_tokens,
        )

    return call_api_once_sdk_stream(
        prompt,
        include_reasoning_effort=include_reasoning_effort,
        include_max_tokens=include_max_tokens,
    )


def get_exception_chain_text(exc: BaseException) -> str:
    parts: List[str] = []
    current: Optional[BaseException] = exc
    visited = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))
        parts.append(str(current))
        current = current.__cause__ or current.__context__

    return "\n".join(parts)


def get_status_code_from_exception(exc: BaseException) -> Optional[int]:
    current: Optional[BaseException] = exc
    visited = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        status_code = getattr(current, "status_code", None)
        if isinstance(status_code, int):
            return status_code

        resp = getattr(current, "response", None)
        if resp is not None:
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                return code

        m = re.search(r"Error code:\s*(\d+)", str(current))
        if m:
            return int(m.group(1))

        m = re.search(r"HTTP status\s+(\d+)", str(current))
        if m:
            return int(m.group(1))

        current = current.__cause__ or current.__context__

    return None


def parse_retry_after_value(value: Any) -> Optional[float]:
    if value is None:
        return None

    value_str = str(value).strip()
    if not value_str:
        return None

    try:
        return float(value_str)
    except Exception:
        pass

    # 兼容 Retry-After: Wed, 21 Oct 2015 07:28:00 GMT
    try:
        dt = parsedate_to_datetime(value_str)
        if dt is not None:
            seconds = dt.timestamp() - time.time()
            return max(0.0, seconds)
    except Exception:
        pass

    return None


def get_retry_after_from_exception(exc: BaseException) -> Optional[float]:
    current: Optional[BaseException] = exc
    visited = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        headers = getattr(current, "headers", None)
        if headers:
            value = headers.get("retry-after") or headers.get("Retry-After")
            parsed = parse_retry_after_value(value)
            if parsed is not None:
                return parsed

        resp = getattr(current, "response", None)
        if resp is not None:
            headers = getattr(resp, "headers", None)
            if headers:
                value = headers.get("retry-after") or headers.get("Retry-After")
                parsed = parse_retry_after_value(value)
                if parsed is not None:
                    return parsed

        body_text = getattr(current, "body_text", None)
        if body_text:
            retry_after = extract_retry_after_from_text(str(body_text))
            if retry_after is not None:
                return retry_after

        retry_after = extract_retry_after_from_text(str(current))
        if retry_after is not None:
            return retry_after

        current = current.__cause__ or current.__context__

    return None


def extract_retry_after_from_text(text: str) -> Optional[float]:
    s = str(text or "")

    # JSON 字段：'retry_after': 120 或 "retry_after": 120
    m = re.search(r"['\"]retry_after['\"]\s*:\s*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))

    # 文本字段：retry-after: 120
    m = re.search(r"retry-after\s*[:=]\s*(\d+(?:\.\d+)?)", s, flags=re.I)
    if m:
        return float(m.group(1))

    return None


def is_unsupported_parameter_error(exc: BaseException) -> bool:
    s = get_exception_chain_text(exc).lower()
    return (
        "reasoning_effort" in s
        or "unsupported parameter" in s
        or "unknown parameter" in s
        or "extra inputs are not permitted" in s
        or "unrecognized request argument" in s
    )


def is_max_tokens_unsupported_error(exc: BaseException) -> bool:
    s = get_exception_chain_text(exc).lower()
    return (
        "max_tokens" in s
        and (
            "unsupported" in s
            or "unknown" in s
            or "extra inputs" in s
            or "unrecognized" in s
        )
    )


def compute_retry_wait(exc: BaseException, attempt: int) -> float:
    """
    兼顾两类场景：
    1. 普通短时 API fail：快速重试，避免无谓等待。
    2. Cloudflare 524 / 明确 retry_after=120：尊重 120 秒级别退避。
    """
    status_code = get_status_code_from_exception(exc)
    retry_after = get_retry_after_from_exception(exc)

    if attempt < len(FAST_RETRY_DELAYS):
        wait_time = FAST_RETRY_DELAYS[attempt]
    else:
        wait_time = FAST_RETRY_DELAYS[-1]

    if status_code == 524:
        wait_time = max(wait_time, MIN_524_BACKOFF)

    if retry_after is not None:
        wait_time = max(wait_time, retry_after)

    wait_time = min(wait_time, MAX_RETRY_WAIT)
    wait_time += random.uniform(0, 2.0)

    return wait_time


def compute_empty_response_wait(attempt: int) -> float:
    if attempt < len(FAST_RETRY_DELAYS):
        wait_time = FAST_RETRY_DELAYS[attempt]
    else:
        wait_time = FAST_RETRY_DELAYS[-1]
    return min(wait_time + random.uniform(0, 1.0), MAX_RETRY_WAIT)


def run_empty_response_healthcheck() -> str:
    """
    当业务 prompt 多次返回空内容后，发送一个简单测试 prompt。
    这里强制使用非流式，避免健康检查本身受第三方流式实现影响。
    """
    log_console(
        "WARN",
        f"业务 prompt 连续返回空内容，开始发送简单测试 prompt：{EMPTY_RESPONSE_HEALTHCHECK_PROMPT!r}"
    )

    try:
        test_response = call_api_once(
            EMPTY_RESPONSE_HEALTHCHECK_PROMPT,
            force_non_stream=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "业务 prompt 多次返回空内容，且简单测试 prompt 调用异常。"
        ) from exc

    if test_response is None or not str(test_response).strip():
        raise RuntimeError(
            "业务 prompt 多次返回空内容，且简单测试 prompt 也返回空内容；"
            "判断 API / 模型 / 网关可能异常，程序退出。"
        )

    log_console(
        "WARN",
        f"简单测试 prompt 正常返回：{str(test_response).strip()!r}。"
        "因此将当前业务任务的空回复写入结果字段。"
    )

    return str(test_response)


def call_api_with_retry(prompt: str) -> Optional[str]:
    last_error: Optional[BaseException] = None

    empty_response_count = 0
    non_empty_error_count = 0

    include_reasoning_effort = True
    include_max_tokens = True

    for attempt in range(MAX_RETRIES):
        try:
            text = call_api_once(
                prompt,
                include_reasoning_effort=include_reasoning_effort,
                include_max_tokens=include_max_tokens,
            )

            if text is None:
                raise ValueError("API returned None.")

            if str(text).strip() == "":
                empty_response_count += 1
                last_error = EmptyResponseError("Received empty response from API.")

                log_console(
                    "WARN",
                    f"API 调用成功但返回空内容，第 {attempt + 1}/{MAX_RETRIES} 次。"
                )

                if attempt < MAX_RETRIES - 1:
                    wait_time = compute_empty_response_wait(attempt)
                    log_console(
                        "WARN",
                        f"{wait_time:.2f}s 后继续重试空回复任务。"
                    )
                    time.sleep(wait_time)

                continue

            return text

        except EmptyResponseError as e:
            last_error = e
            empty_response_count += 1

            if attempt < MAX_RETRIES - 1:
                wait_time = compute_empty_response_wait(attempt)
                log_console(
                    "WARN",
                    f"API 返回空内容，第 {attempt + 1}/{MAX_RETRIES} 次重试，"
                    f"{wait_time:.2f}s 后继续。"
                )
                time.sleep(wait_time)

        except Exception as e:
            last_error = e
            non_empty_error_count += 1

            # 参数不兼容时，优先在同一轮尝试一次参数降级。
            # 注意：这不修改 prompt，只修改请求参数。
            if is_unsupported_parameter_error(e):
                try:
                    if include_reasoning_effort:
                        log_console(
                            "WARN",
                            "检测到 reasoning_effort 或兼容参数可能不被支持，尝试移除 reasoning_effort 后重试当前任务。"
                        )
                        include_reasoning_effort = False

                        text = call_api_once(
                            prompt,
                            include_reasoning_effort=False,
                            include_max_tokens=include_max_tokens,
                        )
                        if str(text).strip():
                            return text

                    if is_max_tokens_unsupported_error(e) and include_max_tokens:
                        log_console(
                            "WARN",
                            "检测到 max_tokens 可能不被支持，尝试移除 max_tokens 后重试当前任务。"
                        )
                        include_max_tokens = False

                        text = call_api_once(
                            prompt,
                            include_reasoning_effort=include_reasoning_effort,
                            include_max_tokens=False,
                        )
                        if str(text).strip():
                            return text

                except Exception as fallback_exc:
                    last_error = fallback_exc
                    e = fallback_exc

            if attempt < MAX_RETRIES - 1:
                wait_time = compute_retry_wait(e, attempt)
                status_code = get_status_code_from_exception(e)
                retry_after = get_retry_after_from_exception(e)

                extra = ""
                if status_code is not None:
                    extra += f"，status_code={status_code}"
                if retry_after is not None:
                    extra += f"，retry_after={retry_after:.0f}"

                log_console(
                    "WARN",
                    f"API 调用失败，第 {attempt + 1}/{MAX_RETRIES} 次重试，"
                    f"{wait_time:.2f}s 后继续{extra}。错误：{e}"
                )
                time.sleep(wait_time)

    # 只有当 MAX_RETRIES 次都是“成功调用但空回复”时，才做简单测试 prompt。
    if empty_response_count >= MAX_RETRIES and non_empty_error_count == 0:
        run_empty_response_healthcheck()

        log_console(
            "WARN",
            "业务 prompt 重试耗尽且均为空，但简单测试 prompt 正常；"
            "当前任务将写入空 target_LLM_answer。"
        )

        return ""

    log_console("ERROR", "API 调用重试耗尽。", exc=last_error)
    raise RuntimeError("API 调用重试耗尽。") from last_error


def strip_markdown_fence_prefix(text: str) -> str:
    """
    去掉回答开头可能出现的 markdown 围栏，例如：
    ```json
    ...
    ```
    ```python
    ...
    ```
    或仅仅是 ```
    """
    s = str(text or "").lstrip("\ufeff").strip()

    whole_block = re.match(r"^\s*```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```+\s*$", s)
    if whole_block:
        return whole_block.group(1).strip()

    open_fence = re.match(r"^\s*```[a-zA-Z0-9_-]*\s*\n?", s)
    if open_fence:
        s = s[open_fence.end():].lstrip()

    s = re.sub(r"\n?```+\s*$", "", s).strip()
    return s


def normalize_answer_text(text: str) -> str:
    s = str(text or "").strip()
    s = strip_markdown_fence_prefix(s)
    return s.strip()


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_json_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json_file(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def flatten_tasks(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat: List[Dict[str, Any]] = []
    for family_index, item in enumerate(data):
        family_id = item.get("id")
        task_family = item.get("task_family", [])
        if not isinstance(task_family, list):
            continue

        for task_index, task in enumerate(task_family):
            if not isinstance(task, dict):
                continue
            flat.append(
                {
                    "family_index": family_index,
                    "task_index": task_index,
                    "family_id": family_id,
                    "level": task.get("level"),
                    "question": task.get("question", ""),
                }
            )
    return flat


def load_completed_task_keys(results_jsonl_path: str) -> Set[Tuple[int, int]]:
    completed: Set[Tuple[int, int]] = set()
    path = Path(results_jsonl_path)
    if not path.exists():
        return completed

    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                family_index = int(rec["family_index"])
                task_index = int(rec["task_index"])
                completed.add((family_index, task_index))
            except Exception as exc:
                log_console("WARN", f"跳过损坏的 results.jsonl 行：{path}:{lineno}", exc=exc)
    return completed


def merge_results_into_data(data: List[Dict[str, Any]], results_jsonl_path: str) -> int:
    updates: Dict[Tuple[int, int], Dict[str, Any]] = {}
    path = Path(results_jsonl_path)
    if not path.exists():
        return 0

    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (int(rec["family_index"]), int(rec["task_index"]))
                updates[key] = rec["update"]
            except Exception as exc:
                log_console("WARN", f"跳过损坏的合并记录：{path}:{lineno}", exc=exc)

    merged_count = 0
    for (family_index, task_index), update in updates.items():
        try:
            data[family_index]["task_family"][task_index].update(update)
            merged_count += 1
        except Exception as exc:
            log_console(
                "WARN",
                f"合并结果失败：family_index={family_index}, task_index={task_index}",
                exc=exc,
            )
    return merged_count


def make_task_uid(family_id: Any, level: Any, family_index: int, task_index: int) -> str:
    return f"family={family_id}|level={level}|idx=({family_index},{task_index})"


def process_one_task(task_meta: Dict[str, Any]) -> Dict[str, Any]:
    family_index = int(task_meta["family_index"])
    task_index = int(task_meta["task_index"])
    family_id = task_meta.get("family_id")
    level = task_meta.get("level")
    question = str(task_meta.get("question", "") or "")
    task_uid = make_task_uid(family_id, level, family_index, task_index)

    log_entry: Dict[str, Any] = {
        "family_index": family_index,
        "task_index": task_index,
        "family_id": family_id,
        "level": level,
        "question": question,
        "model_name": MODEL_NAME,
    }

    if not question.strip():
        log_entry["status"] = "SKIP_EMPTY_QUESTION"
        append_jsonl(LOG_FILE, log_entry)
        return {
            "family_index": family_index,
            "task_index": task_index,
            "update": {
                "target_LLM_answer": "",
                **(
                    {
                        "debug_raw_output": "",
                        "debug_model_name": MODEL_NAME,
                        "debug_status": "SKIP_EMPTY_QUESTION",
                    }
                    if WRITE_DEBUG_FIELDS
                    else {}
                ),
            },
            "success": True,
        }

    prompt = construct_prompt(question)

    try:
        raw_response = call_api_with_retry(prompt)
    except Exception as exc:
        log_entry["status"] = "API_FAIL"
        log_entry["error"] = str(exc)
        append_jsonl(LOG_FILE, log_entry)
        log_console("ERROR", f"任务失败：{task_uid}", exc=exc)

        if EXIT_ON_TASK_API_FAILURE:
            raise RuntimeError(
                f"任务失败且配置为单条失败即退出：{task_uid}"
            ) from exc

        return {
            "family_index": family_index,
            "task_index": task_index,
            "update": {
                "target_LLM_answer": "",
                **(
                    {
                        "debug_raw_output": "",
                        "debug_model_name": MODEL_NAME,
                        "debug_status": "API_FAIL",
                        "debug_error": str(exc),
                    }
                    if WRITE_DEBUG_FIELDS
                    else {}
                ),
            },
            "success": False,
        }

    log_entry["raw_llm_response"] = raw_response

    if raw_response is None:
        log_entry["status"] = "API_FAIL"
        append_jsonl(LOG_FILE, log_entry)
        log_console("ERROR", f"任务失败：{task_uid}")

        if EXIT_ON_TASK_API_FAILURE:
            raise RuntimeError(f"任务返回 None 且配置为单条失败即退出：{task_uid}")

        return {
            "family_index": family_index,
            "task_index": task_index,
            "update": {
                "target_LLM_answer": "",
                **(
                    {
                        "debug_raw_output": "",
                        "debug_model_name": MODEL_NAME,
                        "debug_status": "API_FAIL",
                    }
                    if WRITE_DEBUG_FIELDS
                    else {}
                ),
            },
            "success": False,
        }

    answer = normalize_answer_text(raw_response)

    task_status = "SUCCESS"
    if str(answer).strip() == "":
        task_status = "EMPTY_RESPONSE_HEALTHCHECK_OK"

    log_entry["status"] = task_status
    append_jsonl(LOG_FILE, log_entry)

    update: Dict[str, Any] = {
        "target_LLM_answer": answer,
    }

    if WRITE_DEBUG_FIELDS:
        update.update(
            {
                "debug_raw_output": raw_response,
                "debug_model_name": MODEL_NAME,
                "debug_status": task_status,
            }
        )

    log_console("INFO", f"任务完成：{task_uid}")
    return {
        "family_index": family_index,
        "task_index": task_index,
        "update": update,
        "success": True,
    }


def save_final_output_from_results(input_data: List[Dict[str, Any]]) -> None:
    data_copy = input_data
    merged = merge_results_into_data(data_copy, RESULTS_JSONL)
    write_json_file(OUTPUT_FILE_RESOLVED, data_copy)
    log_console("INFO", f"已刷新输出文件：{OUTPUT_FILE_RESOLVED}，当前合并任务数：{merged}")


def validate_config() -> None:
    if not str(MODEL_NAME).strip():
        raise RuntimeError("MODEL_NAME 不能为空。")
    if not str(INPUT_FILE).strip():
        raise RuntimeError("INPUT_FILE 不能为空。")
    if not str(OPENAI_BASE_URL).strip():
        raise RuntimeError("OPENAI_BASE_URL 不能为空。")
    if not str(OPENAI_API_KEY).strip() or "YOUR_API_KEY_HERE" in str(OPENAI_API_KEY):
        raise RuntimeError("Set CHEMPACT_API_KEY before running this script.")


def main() -> None:
    validate_config()
    ensure_dirs()

    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"Error: {INPUT_FILE} not found.", flush=True)
        return

    try:
        data = read_json_file(INPUT_FILE)
    except Exception as exc:
        print(f"Error reading {INPUT_FILE}: {exc}", flush=True)
        return

    if not isinstance(data, list):
        raise RuntimeError("输入文件顶层应为 list。")

    flat_tasks = flatten_tasks(data)
    completed_keys = load_completed_task_keys(RESULTS_JSONL)
    pending_tasks = [
        t for t in flat_tasks
        if (t["family_index"], t["task_index"]) not in completed_keys
    ]

    log_console(
        "INFO",
        f"共读取 {len(data)} 个 family，展开为 {len(flat_tasks)} 个 task；"
        f"已完成 {len(completed_keys)} 个，待处理 {len(pending_tasks)} 个。"
    )

    processed_since_save = 0

    for idx, task_meta in enumerate(pending_tasks, start=1):
        family_index = task_meta["family_index"]
        task_index = task_meta["task_index"]
        family_id = task_meta.get("family_id")
        level = task_meta.get("level")

        log_console(
            "INFO",
            f"处理进度 {idx}/{len(pending_tasks)}："
            f"family_id={family_id}, level={level}, "
            f"family_index={family_index}, task_index={task_index}"
        )

        result = process_one_task(task_meta)

        # 仅成功任务写入 results.jsonl。
        # 如果 EXIT_ON_TASK_API_FAILURE=True，失败任务会直接抛异常退出，不会走到这里。
        if result.get("success", False):
            append_jsonl(
                RESULTS_JSONL,
                {
                    "family_index": result["family_index"],
                    "task_index": result["task_index"],
                    "update": result["update"],
                }
            )
            processed_since_save += 1

        if processed_since_save >= SAVE_EVERY:
            try:
                fresh_data = read_json_file(INPUT_FILE)
                if not isinstance(fresh_data, list):
                    raise RuntimeError("输入文件顶层应为 list。")
                save_final_output_from_results(fresh_data)
                processed_since_save = 0
            except Exception as exc:
                log_console("WARN", "阶段性保存最终输出失败。", exc=exc)

    fresh_data = read_json_file(INPUT_FILE)
    if not isinstance(fresh_data, list):
        raise RuntimeError("输入文件顶层应为 list。")
    save_final_output_from_results(fresh_data)

    log_console("INFO", f"处理完成，结果已保存到：{OUTPUT_FILE_RESOLVED}")
    log_console("INFO", f"工作目录：{WORK_DIR_RESOLVED}")
    log_console("INFO", f"日志文件：{LOG_FILE}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_console("ERROR", "用户手动中断程序。")
        raise
    except Exception as exc:
        log_console("ERROR", "程序异常退出。", exc=exc)
        raise
