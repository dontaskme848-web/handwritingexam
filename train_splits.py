"""
train_splits.py - trains the same CRNN on DIFFERENT train / validation / test splits
                  and compares how well each one does on its own test part.

The IAM-line dataset comes already split (about 62% / 9% / 28%).
Here we pour all 10,373 lines into one pile, shuffle them once, and cut the
pile again with our own percentages, for example 50 / 25 / 25.

Run:   python train_splits.py                     (3 splits, 10 epochs each)
       python train_splits.py --epochs 30         (longer, better models)
       python train_splits.py --limit 600 --epochs 2   (quick test, a few minutes)
       python train_splits.py --splits 60-20-20 90-5-5  (pick your own splits)

Result: one model per split  -> model_50_25_25.pt, model_70_15_15.pt, ...
        a comparison table   -> splits_results.txt
        everything printed   -> splits_log.txt
Your normal hand_model.pt is NOT touched.
"""
import argparse
import random
import sys
import time

import torch

from model import CRNN
from train import prepare, evaluate, train, Tee


def load_all(limit=None):
    """Load every line from the dataset (train + validation + test) into one pile."""
    from datasets import load_dataset
    ds = load_dataset("Teklia/IAM-line")
    pile = []
    for split in ("train", "validation", "test"):
        part = ds[split]
        pile += [(part[i]["image"], part[i]["text"]) for i in range(len(part))]
    random.Random(42).shuffle(pile)   # fixed seed 42 = same shuffle every time, so runs are fair
    if limit:
        pile = pile[:limit]
    return pile


def cut(pile, train_pct, val_pct):
    """Cut the pile into 3 parts using the percentages. Whatever is left is test."""
    n = len(pile)
    a = n * train_pct // 100
    b = a + n * val_pct // 100
    return pile[:a], pile[a:b], pile[b:]


def test_model(path, test_samples):
    """Load the best saved model and give it the final exam (the test part)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(path, map_location=device)
    chars = saved["chars"]
    model = CRNN(len(chars)).to(device)
    model.load_state_dict(saved["weights"])
    te_img, _, te_txt = prepare(test_samples, chars)
    score, preds = evaluate(model, te_img, te_txt, chars, device)
    return score, preds, te_txt


if __name__ == "__main__":
    sys.stdout = Tee("splits_log.txt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["50-25-25", "70-15-15", "80-10-10"],
                    help="train-val-test percentages, e.g. 50-25-25")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="use only N lines in total (for testing)")
    a = ap.parse_args()

    pile = load_all(a.limit)
    print(f"Total lines in the pile: {len(pile)}")

    results = []
    for s in a.splits:
        tr_pct, va_pct, te_pct = (int(p) for p in s.split("-"))
        if tr_pct + va_pct + te_pct != 100:
            print(f"Skipping {s}: the three numbers must add up to 100")
            continue

        tr, va, te = cut(pile, tr_pct, va_pct)
        name = f"model_{tr_pct}_{va_pct}_{te_pct}.pt"
        print("\n" + "=" * 60)
        print(f"SPLIT {s}:  train {len(tr)}  |  validation {len(va)}  |  test {len(te)}")
        print("=" * 60)

        t0 = time.time()
        train(tr, va, epochs=a.epochs, batch_size=a.batch, out_path=name)
        minutes = (time.time() - t0) / 60

        test_cer, preds, truths = test_model(name, te)
        print(f"TEST CER for {s}: {test_cer * 100:.1f}%   (training took {minutes:.0f} min)")
        print(f"   true: {truths[0]}\n   read: {preds[0]}")
        results.append((s, len(tr), len(va), len(te), test_cer, minutes, name))

    # final comparison table
    lines = ["", "RESULTS (lower test CER = better)",
             f"{'split':<10}{'train':>7}{'val':>7}{'test':>7}{'test CER':>10}{'minutes':>9}  model file",
             "-" * 72]
    for s, n_tr, n_va, n_te, c, m, name in results:
        lines.append(f"{s:<10}{n_tr:>7}{n_va:>7}{n_te:>7}{c * 100:>9.1f}%{m:>9.0f}  {name}")
    table = "\n".join(lines)
    print(table)
    with open("splits_results.txt", "w", encoding="utf-8") as f:
        f.write(table + "\n")
