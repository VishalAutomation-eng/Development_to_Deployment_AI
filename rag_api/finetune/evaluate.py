"""Task 6: same test set, base+prompt vs fine-tuned. Greedy decoding, single attempt (no retry, no guided JSON).

    python finetune/evaluate.py --mode base --name base                         # Qwen + Task 4 prompt
    python finetune/evaluate.py --mode ft --adapter finetune/runs/qwen-invoice/adapter --name finetuned
    python finetune/evaluate.py --mode ft --name base-shortprompt               # base model, chhota prompt (ablation)

Splits: test_real (Task 4 ke 10, layouts training mein nahi) + test_synth (40, training jaisa distribution).
Output: finetune/results/<name>.json (summary per split + har document ka raw output -> manual review).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import load, messages, score, summarize  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def load_model(name: str, adapter: str | None, four_bit: bool):
    if four_bit:
        from transformers import BitsAndBytesConfig
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=compute)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0},
                                                     torch_dtype=compute)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int) -> tuple[list[str], list[int]]:
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    texts = tok.batch_decode(new, skip_special_tokens=True)
    n_tokens = [int((row != tok.pad_token_id).sum()) for row in new]
    return texts, n_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter folder (fine-tuned)")
    ap.add_argument("--mode", choices=["base", "ft"], required=True, help="prompt: base = Task 4 prompt, ft = short")
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", default="test_real,test_synth")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()
    four_bit = not a.no_4bit
    if four_bit and not torch.cuda.is_available():
        sys.exit("CUDA GPU nahi mila (CPU test: --no-4bit)")

    tok = AutoTokenizer.from_pretrained(a.adapter or a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                       # batched generation: padding baayein
    model = load_model(a.model, a.adapter, four_bit)

    report = {"name": a.name, "model": a.model, "adapter": a.adapter, "prompt_mode": a.mode,
              "max_new_tokens": a.max_new_tokens, "splits": {}}
    for split in a.splits.split(","):
        rows = load(split, a.limit)
        results, t0, gen_tokens = [], time.perf_counter(), 0
        for i in range(0, len(rows), a.batch):
            chunk = rows[i: i + a.batch]
            prompts = [tok.apply_chat_template(messages(r["text"], a.mode), tokenize=False, add_generation_prompt=True)
                       for r in chunk]
            texts, ntoks = generate(model, tok, prompts, a.max_new_tokens)
            gen_tokens += sum(ntoks)
            for r, t, n in zip(chunk, texts, ntoks):
                res = score(r, t)
                res["output_tokens"] = n
                res["truncated"] = n >= a.max_new_tokens
                results.append(res)
            print(f"  {split} {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
        secs = time.perf_counter() - t0
        summary = summarize(results)
        summary.update(seconds_total=round(secs, 1), seconds_per_doc=round(secs / len(rows), 2),
                       output_tokens_per_doc=round(gen_tokens / len(rows)),
                       prompt_tokens_example=len(tok(prompts[0], add_special_tokens=False)["input_ids"]),
                       truncated=sum(r["truncated"] for r in results))
        report["splits"][split] = {"summary": summary, "results": results}
        print(f"{a.name} {split}: valid JSON {summary['valid_json']:.0%}, schema {summary['schema_valid']:.0%}, "
              f"fields {summary['field_accuracy']:.1%}, items {summary['line_item_accuracy']:.1%}, "
              f"docs fully correct {summary['docs_fully_correct']:.0%}, {summary['seconds_per_doc']}s/doc", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{a.name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
