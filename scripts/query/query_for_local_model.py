import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

# ================= 配置区域 =================
MODEL_PATH = os.getenv("CHEMPACT_MODEL_PATH", "ChemDFM-R-14B")
INPUT_FILE = os.getenv("CHEMPACT_INPUT_FILE", "data/benchmark/chempact_benchmark.json")
OUTPUT_FILE = os.getenv("CHEMPACT_OUTPUT_FILE", "target_model_answers.json")
BATCH_SIZE = int(os.getenv("CHEMPACT_BATCH_SIZE", "8"))


# ===========================================

def load_model():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="cuda",
        trust_remote_code=True
    )
    model.eval()
    return tokenizer, model


def extract_answer(text):
    """
    修正后的提取逻辑：
    1. 优先匹配标准的 <answer>...</answer>
    2. 如果失败，匹配 <answer>... 到底 (防止模型没写完)
    3. 如果还失败，返回空
    """
    # 模式1: 完整标签
    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # 模式2: 只有开始标签（容错处理）
    match_loose = re.search(r'<answer>(.*)', text, re.DOTALL)
    if match_loose:
        return match_loose.group(1).strip()

    return ""


def main():
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found.")
        return

    tokenizer, model = load_model()

    system_prompt = """You are a helpful assistant that is good at reasoning. You always reason thoroughly before giving response. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively. i.e.,<think>reasoning process here</think><answer>answer here</answer>"""

    results = []

    print(f"Starting inference on {len(data)} items...")

    for i in tqdm(range(0, len(data), BATCH_SIZE), desc="Processing Batches"):
        batch_data = data[i: i + BATCH_SIZE]
        batch_prompts = []

        # 1. 构建 Prompt
        for item in batch_data:
            instruction = item.get("question", "")
            message = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instruction}
            ]
            prompt_str = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            batch_prompts.append(prompt_str)

        # 2. Tokenize & Padding
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to("cuda")

        # 记录输入部分的长度，用于后续切分
        input_token_len = inputs["input_ids"].shape[1]

        # 3. Generate
        generation_config = GenerationConfig(
            do_sample=True,
            top_k=20,
            top_p=0.9,
            temperature=0.9,
            max_new_tokens=2048,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

        with torch.no_grad():
            outputs = model.generate(**inputs, generation_config=generation_config)

        # 4. !!!关键修正!!!：只解码新生成的 Token
        # outputs 包含 [input_tokens + generated_tokens]
        # 我们切片取 [input_token_len:] 之后的部分
        generated_tokens = outputs[:, input_token_len:]

        generated_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        # 5. 提取与保存
        for idx, gen_text in enumerate(generated_texts):
            original_item = batch_data[idx]

            extracted_answer = extract_answer(gen_text)

            new_item = original_item.copy()

            # 如果提取失败，为了调试，我们将 LLM 的原始输出也存下来
            if not extracted_answer:
                new_item["target_LLM_answer"] = "PARSE_ERROR"
                new_item["debug_raw_output"] = gen_text  # 保存原始输出以便查看原因
            else:
                new_item["debug_raw_output"] = gen_text
                new_item["target_LLM_answer"] = extracted_answer

            results.append(new_item)

        # 打印第一个批次的第一个结果，用于实时检查是否正常
        if i == 0:
            print("\n--- Debug: First Generated Response ---")
            print(f"Raw Output: {generated_texts[0][:200]}...")  # 只打印前200字符
            print(f"Extracted: {results[0]['target_LLM_answer']}")
            print("---------------------------------------\n")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\nProcessing complete. Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
