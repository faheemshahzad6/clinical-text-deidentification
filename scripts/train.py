"""Stage 3: fine-tune a token-classification model on the training notes, then save token scores for dev and test."""

from __future__ import annotations

import argparse
import json
import random
import resource
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from clinical_text_deidentification.io import DATA, MODELS, SEED, notes, write_json
from clinical_text_deidentification.model import LABELS, encode_note


def batches(items: list, size: int, shuffle: bool, rng: random.Random):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        yield [items[j] for j in idx[i:i + size]]


def collate(chunks: list[dict], pad_id: int, device) -> dict:
    n = max(len(c["input_ids"]) for c in chunks)
    ids = torch.full((len(chunks), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(chunks), n), dtype=torch.long)
    lab = torch.full((len(chunks), n), -100, dtype=torch.long)
    for i, c in enumerate(chunks):
        k = len(c["input_ids"])
        ids[i, :k] = torch.tensor(c["input_ids"])
        att[i, :k] = 1
        if "labels" in c:
            lab[i, :k] = torch.tensor(c["labels"])
    return {"input_ids": ids.to(device), "attention_mask": att.to(device), "labels": lab.to(device)}


@torch.no_grad()
def predict(model, tok, ns: list[dict], device, bs: int) -> list[np.ndarray]:
    """Per-note token probabilities; overlapping windows are averaged."""
    model.eval()
    out = []
    for n in ns:
        enc = encode_note(tok, n["text"], None)
        acc = np.zeros((enc["n"], len(LABELS)), dtype=np.float32)
        cnt = np.zeros((enc["n"], 1), dtype=np.float32)
        for group in batches(enc["chunks"], bs, False, random.Random(0)):
            b = collate(group, tok.pad_token_id, device)
            p = torch.softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits, -1)
            p = p.float().cpu().numpy()
            for c, pi in zip(group, p):
                k = c["end"] - c["start"]
                acc[c["start"]:c["end"]] += pi[1:k + 1]
                cnt[c["start"]:c["end"]] += 1
        out.append(acc / np.maximum(cnt, 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only this many training notes (smoke run)")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={lab: i for i, lab in enumerate(LABELS)}).to(device)
    train = notes("train")[: args.limit or None]
    chunks = [c for n in train for c in encode_note(tok, n["text"], n["spans"])["chunks"]]
    steps = int(len(chunks) / args.bs * args.epochs + 0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = random.Random(SEED)
    t0, step, losses = time.time(), 0, []
    model.train()
    while step < steps:
        for group in batches(chunks, args.bs, True, rng):
            b = collate(group, tok.pad_token_id, device)
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"loss is not finite at step {step}; stopping")
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {np.mean(losses[-50:]):.4f} {time.time() - t0:.0f}s", flush=True)
            if step >= steps:
                break
    train_secs = time.time() - t0
    out_dir = MODELS / "deid-token-classifier"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    pred_secs = {}
    for split in ("dev", "test"):
        t1 = time.time()
        probs = predict(model, tok, notes(split), device, 32)
        pred_secs[split] = round(time.time() - t1, 1)
        np.savez_compressed(DATA / f"probs_{split}.npz", *probs)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    mps_gb = torch.mps.driver_allocated_memory() / 1e9 if device.type == "mps" else 0.0
    write_json("train.json", {
        "model": args.model, "labels": LABELS, "train_notes": len(train), "train_windows": len(chunks),
        "epochs": args.epochs, "learning_rate": args.lr, "batch_size": args.bs, "steps": steps,
        "max_window_tokens": 256, "seed": SEED, "device": device.type,
        "train_seconds": round(train_secs, 1), "predict_seconds": pred_secs,
        "final_loss_last_50_steps": round(float(np.mean(losses[-50:])), 5),
        "peak_process_memory_gb": round(peak_gb, 2), "mps_driver_memory_at_end_gb": round(mps_gb, 2),
        "note": "machine shared with other jobs; times are indicative only",
    })
    print(json.dumps({"train_seconds": train_secs, "peak_gb": peak_gb}))


if __name__ == "__main__":
    main()
