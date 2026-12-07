"""Task 6: results/*.json + runs/*/train_report.json -> comparison table (Markdown).

    python finetune/compare.py base finetuned gpt-oss-120b [--report finetune/runs/qwen-invoice/train_report.json]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pct(x):
    return f"{x:.1%}" if x is not None else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--report", default=str(HERE / "runs" / "qwen-invoice" / "train_report.json"))
    a = ap.parse_args()
    runs = [json.loads((HERE / "results" / f"{n}.json").read_text()) for n in a.names]

    for split, title in (("test_real", "Task 4 invoices (10, layouts never seen in training)"),
                         ("test_synth", "Synthetic held-out (40, same generator as training)")):
        print(f"\n### {title}\n")
        print("| Model | Prompt | Valid JSON | Schema valid | Field accuracy | Line items | Docs fully correct | s/doc | out tokens/doc |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in runs:
            s = r["splits"].get(split, {}).get("summary")
            if not s:
                continue
            label = r["model"].split("/")[-1] + (" + LoRA" if r.get("adapter") else "")
            prompt = {"base": "Task 4 prompt (rules + schema)", "ft": "short"}[r["prompt_mode"]] + \
                (" + guided JSON" if r.get("guided_json") else "")
            print(f"| {label} | {prompt} | {pct(s['valid_json'])} | {pct(s['schema_valid'])} | "
                  f"{pct(s['field_accuracy'])} | {pct(s['line_item_accuracy'])} | {pct(s['docs_fully_correct'])} | "
                  f"{s['seconds_per_doc']} | {s.get('output_tokens_per_doc', '-')} |")
        for r in runs:
            s = r["splits"].get(split, {}).get("summary")
            if s:
                worst = sorted(((v, k) for k, v in s["wrong_fields"].items() if v), reverse=True)[:4]
                print(f"\n{r['name']}: most wrong fields: {', '.join(f'{k} ({v})' for v, k in worst) or 'none'}")

    rp = Path(a.report)
    if rp.exists():
        t = json.loads(rp.read_text())
        d, lo, tr, hw = t["dataset"], t["lora"], t["training"], t["hardware"]
        print("\n### Training run\n")
        print("| Item | Value |\n|---|---|")
        for k, v in [("Base model", t["model"]), ("Method", t["method"]),
                     ("Dataset", f"{d['train']} train / {d['val']} val examples, median {d['train_tokens_median']} tokens"),
                     ("LoRA", f"rank {lo['rank']}, alpha {lo['alpha']}, dropout {lo['dropout']}, all linear layers, "
                              f"{lo['trainable_params']:,} trainable params ({lo['trainable_pct']}%)"),
                     ("Epochs / steps", f"{tr['epochs']} / {tr['steps']} (effective batch {tr['effective_batch']}, lr {tr['lr']})"),
                     ("Training time", f"{tr['train_seconds'] / 60:.1f} min on {hw['gpu']}, peak VRAM {hw['peak_vram_gb']} GB"),
                     ("Loss", f"train {tr['final_train_loss']}, val {tr['final_eval_loss']}")]:
            print(f"| {k} | {v} |")


if __name__ == "__main__":
    main()
