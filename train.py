"""
train.py - trains CRNN from scratch on the IAM-line dataset (Teklia/IAM-line).

Run:   python train.py              (full training, default 30 epochs)
       python train.py --epochs 5   (shorter run)
       python train.py --limit 500  (quick test on 500 lines only)

Result: hand_model.pt  (the trained model, used by demo.py)
"""
import argparse
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from model import CRNN, preprocess, greedy_decode, cer


def load_iam(limit=None):
    """Load the dataset we already have (from the Hugging Face cache)."""
    from datasets import load_dataset
    ds = load_dataset("Teklia/IAM-line")

    def pick(split):
        part = ds[split] # splits the data into three sectors ( train : 6500 valid : 1000 test : 3000) data alrdy comes splited 
        n = len(part) if limit is None else min(limit, len(part))
        return [(part[i]["image"], part[i]["text"]) for i in range(n)]

    return pick("train"), pick("validation") # returning both train and validation only


def prepare(samples, chars):
    """Preprocess every picture ONCE and keep it in memory (makes training fast)."""
    idx = {c: i + 1 for i, c in enumerate(chars)}     # 0 is reserved for blank => builds a dictonary where the first index is 1 
    images = np.stack([preprocess(img) for img, _ in samples])
    labels = [[idx[c] for c in text if c in idx] for _, text in samples] # makes an array for every img and its lebal basically preparing
    texts = [t for _, t in samples] # this only keeps the text from the our dict
    return images, labels, texts


def batches(images, labels, size, shuffle):
    order = list(range(len(images)))
    if shuffle:
        random.shuffle(order) # sometimes shuffle is needed when validating for false accurecy" 
    for s in range(0, len(order), size):
        ids = order[s:s + size]
        """The line below takes 16 grayscale pictures, turns them into PyTorch tensors, normalizes the pixels from 0–255 to 0–1, and adds a channel dimension so the CNN can read them"""
        x = torch.from_numpy(images[ids]).float().div(255).unsqueeze(1)  
        y = [labels[i] for i in ids] # bascially its like the answer the x and x is the question u grab y from the lebaled above
        yield ids, x, y # turns func into generators hands one frame by frame for each x y 

# cnn start : 
@torch.no_grad()
def evaluate(model, images, texts, chars, device):
    model.eval()
    preds = []
    for ids, x, _ in batches(images, [[]] * len(images), 32, shuffle=False):
        preds += greedy_decode(model(x.to(device)), chars) # forces the model to pick a chara in each blank space with highest probabiity
    score = sum(cer(p, t) for p, t in zip(preds, texts)) / len(texts)
    return score, preds


def train(train_samples, val_samples, epochs=30, batch_size=16, lr=1e-3,
          out_path="hand_model.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu" # picks cuba or cpu : cuba is the nivida gpu if not cpu
    print(f"Device: {device}")

    # 1) the alphabet = every character that appears in the training text
    chars = "".join(sorted(set("".join(t for _, t in train_samples))))
    print(f"Alphabet ({len(chars)} characters): {chars}")

    # 2) pictures -> numbers
    t0 = time.time()
    tr_img, tr_lab, _ = prepare(train_samples, chars)
    va_img, _, va_txt = prepare(val_samples, chars)
    print(f"Prepared {len(tr_img)} train / {len(va_img)} validation lines "
          f"in {time.time() - t0:.0f}s") # jus to print how long it took to train each img

    # 3) model, loss, optimiser : aka ctc
    model = CRNN(len(chars)).to(device) # this is a way of inisilizing the model also crnn is  Convolutional Recurrent Neural Network
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    ctc = nn.CTCLoss(blank=0, zero_infinity=True) # its trying to predict the letter multiple times as there is no lebals for each letter
    """basicly u get multi prediction and the result is smth thats like a a a _ _ _ c c _ so on so it takes these n merge em into one"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * ((len(tr_img) + batch_size - 1) // batch_size))

    best = float("inf") # it sees which version of the model is best and saves it :D
    for ep in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for _, x, y in batches(tr_img, tr_lab, batch_size, shuffle=True):
            x = x.to(device)
            logp = model(x).log_softmax(-1).permute(1, 0, 2)          # (T, B, C)
            targets = torch.tensor([c for seq in y for c in seq], dtype=torch.long)
            tgt_len = torch.tensor([len(seq) for seq in y], dtype=torch.long)
            in_len = torch.full((x.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, targets, in_len, tgt_len)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item() * x.size(0)

        score, preds = evaluate(model, va_img, va_txt, chars, device)
        print(f"Epoch {ep:2d}/{epochs}  loss {total / len(tr_img):.3f}  "
              f"val CER {score * 100:.1f}%  ({time.time() - t0:.0f}s)")
        print(f"   true: {va_txt[0]}\n   read: {preds[0]}")

        if score < best:                      # keep only the best version
            best = score
            torch.save({"weights": model.state_dict(), "chars": chars}, out_path)
            print(f"   saved -> {out_path}")

    print(f"Done. Best validation CER: {best * 100:.1f}%")


class Tee: # this is for logs
    """Print to the screen AND save everything to train_log.txt."""
    def __init__(self, path):
        self.screen, self.file = sys.stdout, open(path, "a", encoding="utf-8")
    def write(self, text):
        self.screen.write(text); self.file.write(text); self.file.flush()
    def flush(self):
        self.screen.flush(); self.file.flush()


if __name__ == "__main__": # bascially here where things start all the above r jus inisilazation
    sys.stdout = Tee("train_log.txt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="use only N lines per split")
    a = ap.parse_args()

    tr, va = load_iam(a.limit)
    train(tr, va, epochs=a.epochs, batch_size=a.batch)
