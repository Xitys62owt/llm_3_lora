"""Greedy tool-call generation with Qwen3.5-0.8B."""

import argparse
import json
import math
import random
from pathlib import Path

from score import read_jsonl


MODEL_ID = "Qwen/Qwen3.5-0.8B"
INFERENCE_CONFIG = "hw03_inference.json"
SYSTEM_PROMPT = (
    'Select the tools needed to fulfill the user request. Return only a JSON array '
    'of objects with "name" and "arguments" keys. Copy tool and parameter names '
    'exactly and use the parameter types in the tool descriptions. '
    'Use only the listed tools and arguments you can determine from the request. '
    'If no tool can fulfill the request, return [].'
)


def dump_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_rows(path):
    rows, bad = read_jsonl(path)
    if bad or not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected nonempty JSONL with unique ids in {path}")
    return rows


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(dump_json(row) + "\n")
    temporary.replace(path)


def without_answer_tools(row):
    called = {call["name"] for call in row["answers"]}
    remaining = [tool for tool in row["tools"] if tool["name"] not in called]
    return {**row, "id": f'{row["id"]}_no_tool', "tools": remaining, "answers": []}


def demonstration_rows(train_rows, seed):
    rng = random.Random(seed)
    single = rng.choice([row for row in train_rows if len(row["answers"]) == 1])
    multiple = rng.choice([row for row in train_rows if len(row["answers"]) > 1])
    other = [
        without_answer_tools(row)
        for row in train_rows
        if row["id"] not in {single["id"], multiple["id"]}
    ]
    return [single, multiple, rng.choice([row for row in other if row["tools"]])]


def user_message(row):
    return {
        "role": "user",
        "content": f'Tools:\n{dump_json(row["tools"])}\n\nRequest:\n{row["query"]}',
    }


def render_prompt(tokenizer, row, demonstrations=()):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in demonstrations:
        messages.extend([
            user_message(example),
            {"role": "assistant", "content": dump_json(example["answers"])},
        ])
    messages.append(user_message(row))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {text}")
    return value


def parse_calls(text):
    text = text.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
        text = "\n".join(lines[1:-1])
    try:
        calls = json.loads(text, parse_constant=finite_float, parse_float=finite_float)
    except (ValueError, RecursionError):
        return None
    if not isinstance(calls, list):
        return None
    if any(
        not isinstance(call, dict)
        or not isinstance(call.get("name"), str)
        or not call["name"]
        or not isinstance(call.get("arguments"), dict)
        for call in calls
    ):
        return None
    return [{"name": call["name"], "arguments": call["arguments"]} for call in calls]


def load_model(*, quantized=False, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Select a GPU runtime in Colab.")
    kwargs = {
        "device_map": {"": 0},
        "dtype": torch.float32 if training or quantized else torch.float16,
    }
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    return model, tokenizer


def predict(rows, adapter, *, demonstrations=(), batch_size=4, max_new_tokens=384):
    import torch
    from peft import PeftModel
    from transformers.utils.hub import cached_file

    quantized = False
    if adapter != "none":
        metadata = cached_file(adapter, INFERENCE_CONFIG, _raise_exceptions_for_missing_entries=False)
        if metadata:
            quantized = json.loads(Path(metadata).read_text(encoding="utf-8"))["quantized"]
    model, tokenizer = load_model(quantized=quantized)
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer.padding_side = "left"
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [render_prompt(tokenizer, row, demonstrations) for row in batch]
            inputs = tokenizer(
                prompts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(model.device)
            sequences = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )
            continuations = sequences[:, inputs.input_ids.shape[1] :]
            texts = tokenizer.batch_decode(continuations, skip_special_tokens=True)
            predictions.extend(
                {"id": row["id"], "calls": parse_calls(answer)}
                for row, answer in zip(batch, texts)
            )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Adapter directory, Hub id or none")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--few-shot-train", type=Path, help="Source of three demonstrations")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--max-new-tokens", default=384, type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.limit if args.limit is not None else 1) < 1:
        parser.error("Batch size, generation budget and limit must be positive.")
    rows = load_rows(args.input)
    demonstrations = (
        demonstration_rows(load_rows(args.few_shot_train), args.seed)
        if args.few_shot_train else ()
    )
    predictions = predict(
        rows[:args.limit], args.adapter, demonstrations=demonstrations,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
    )
    write_rows(args.output, predictions)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
