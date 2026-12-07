"""Task 6: QLoRA fine-tune of a small open model on invoice -> JSON (Colab T4 / any CUDA GPU).

    python finetune/train_qlora.py                                    # Qwen2.5-1.5B-Instruct, r=16, 3 epochs
    python finetune/train_qlora.py --model Qwen/Qwen2.5-0.5B-Instruct --epochs 2
    python finetune/train_qlora.py --no-4bit --limit 8 --max-steps 2  # CPU smoke test (code path only)

QLoRA = base weights 4-bit (NF4, frozen) + chhote LoRA adapters (rank r) jo train hote hain.
1.5B model ~1.2 GB VRAM mein aata hai; sirf ~1% parameters train hote hain.

Loss sirf assistant ke JSON pe (prompt tokens = -100): model ko document "yaad" nahi karna, format +
extraction seekhna hai. Output: <out>/adapter (LoRA weights) + <out>/train_report.json (dataset size,
rank, epochs, training time, GPU, losses) -> compare.py table mein jaata hai.
"""
import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,  # noqa: E402
                          TrainerCallback, TrainingArguments)

from common import load, messages, target  # noqa: E402


def build_example(tok, row: dict, max_len: int) -> dict | None:
    msgs = messages(row["text"], "ft")
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": target(row["label"])}], tokenize=False)
    if not full.startswith(prompt):
        raise RuntimeError("chat template: prompt is not a prefix of the full conversation")
    completion = full[len(prompt):].rstrip("\n")         # JSON + end-of-turn token (model ko rukna bhi seekhna hai)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return {"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


class LossLog(TrainerCallback):
    def __init__(self):
        self.train, self.eval = [], []

    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        if "loss" in logs:
            self.train.append({"step": state.global_step, "loss": round(logs["loss"], 4)})
        if "eval_loss" in logs:
            self.eval.append({"epoch": round(state.epoch or 0, 2), "eval_loss": round(logs["eval_loss"], 4)})


def load_model(name: str, four_bit: bool):
    """4-bit (QLoRA) GPU pe; --no-4bit = CPU smoke test (fp32)."""
    if four_bit:
        from transformers import BitsAndBytesConfig
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # T4: fp16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=compute)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0},
                                                     torch_dtype=compute)
        return model, compute
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32), torch.float32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, help="train examples (smoke test)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out", default="finetune/runs/qwen-invoice")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    four_bit = not a.no_4bit
    if four_bit and not torch.cuda.is_available():
        sys.exit("CUDA GPU nahi mila. Colab: Runtime -> Change runtime type -> T4 GPU. (CPU test: --no-4bit)")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def encode(split, limit=None):
        rows = load(split, limit)
        ex = [build_example(tok, r, a.max_len) for r in rows]
        kept = [e for e in ex if e]
        return kept, len(rows) - len(kept)

    train, skipped = encode("train", a.limit)
    val, _ = encode("val", max(2, a.limit // 4) if a.limit else None)
    lengths = sorted(len(e["input_ids"]) for e in train)
    print(f"train {len(train)} examples (skipped {skipped} > {a.max_len} tokens), val {len(val)}, "
          f"tokens median {lengths[len(lengths) // 2]} max {lengths[-1]}", flush=True)

    model, compute = load_model(a.model, four_bit)
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules="all-linear")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)", flush=True)

    targs = dict(output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, max_steps=a.max_steps,
                 per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
                 gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
                 logging_steps=5, save_strategy="no", report_to="none",
                 remove_unused_columns=False, gradient_checkpointing=four_bit,
                 fp16=four_bit and compute == torch.float16, bf16=four_bit and compute == torch.bfloat16,
                 optim="paged_adamw_8bit" if four_bit else "adamw_torch", use_cpu=not four_bit)
    # transformers 4.x vs 5.x naam badle: warmup_ratio -> warmup_steps (float = ratio), evaluation_strategy
    # -> eval_strategy. Jo naam installed version samajhta hai wahi bhejo (Colab ka version pehle se pata nahi).
    params = inspect.signature(TrainingArguments.__init__).parameters
    targs["warmup_ratio" if "warmup_ratio" in params else "warmup_steps"] = 0.05
    targs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    args = TrainingArguments(**targs)
    log = LossLog()
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=Collator(tok.pad_token_id), callbacks=[log])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = trainer.train()
    train_secs = time.perf_counter() - t0
    final_eval = trainer.evaluate()

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    eff_batch = a.batch * a.grad_accum
    report = {
        "model": a.model, "method": "QLoRA (4-bit NF4 + LoRA)" if four_bit else "LoRA fp32 (CPU smoke test)",
        "dataset": {"train": len(train), "val": len(val), "skipped_too_long": skipped,
                    "train_tokens_median": lengths[len(lengths) // 2], "train_tokens_max": lengths[-1],
                    "train_tokens_total": sum(lengths)},
        "lora": {"rank": a.rank, "alpha": a.alpha, "dropout": a.dropout, "target_modules": "all-linear",
                 "trainable_params": trainable, "trainable_pct": round(100 * trainable / total, 3)},
        "training": {"epochs": a.epochs, "lr": a.lr, "effective_batch": eff_batch, "max_len": a.max_len,
                     "steps": result.global_step,
                     "planned_steps": a.max_steps if a.max_steps > 0 else math.ceil(len(train) / eff_batch) * math.ceil(a.epochs),
                     "train_seconds": round(train_secs, 1), "final_train_loss": round(result.training_loss, 4),
                     "final_eval_loss": round(final_eval.get("eval_loss", float("nan")), 4)},
        "hardware": {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                     "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None},
        "loss_curve": log.train, "eval_curve": log.eval,
        "versions": {"torch": torch.__version__, **{m: __import__(m).__version__ for m in ("transformers", "peft")}},
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("dataset", "lora", "training", "hardware")}, indent=2))


if __name__ == "__main__":
    main()
