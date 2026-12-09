"""
model.py - our own handwriting recognition model (built from scratch, no pretrained weights).

Idea in one line:
    picture of a handwritten line  ->  CNN (finds pen strokes)  ->  LSTM (reads left to right)  ->  letters

It is trained with CTC loss, which lets the model learn WITHOUT us telling it
where each letter is in the picture. We only give it the picture and the sentence.
"""
import re

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

IMG_H = 64     # every line image is resized to this height
IMG_W = 800    # ... and padded to this width


# ---------------------------------------------------------------------------
# 1) Turning a picture into numbers
# ---------------------------------------------------------------------------
def preprocess(img: Image.Image) -> np.ndarray:
    """Grayscale, resize to height 64 (keep shape), pad to width 800.
    Returns a uint8 array where ink = bright and paper = 0."""
    img = img.convert("L")
    w, h = img.size
    new_w = max(1, min(IMG_W, int(w * IMG_H / h)))
    img = img.resize((new_w, IMG_H), Image.BILINEAR)
    canvas = Image.new("L", (IMG_W, IMG_H), 255)   # white paper
    canvas.paste(img, (0, 0))
    return 255 - np.array(canvas, dtype=np.uint8)  # invert: ink becomes bright


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint8 (H, W) -> float tensor (1, H, W) between 0 and 1."""
    return torch.from_numpy(arr).float().div(255.0).unsqueeze(0)


# ---------------------------------------------------------------------------
# 2) The network
# ---------------------------------------------------------------------------
def conv_block(c_in, c_out, pool):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), # 3d to 2d for simple
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class CRNN(nn.Module):
    def __init__(self, num_chars: int):
        super().__init__()
        # CNN: 64x800 picture -> 4x200 grid of 128 features
        self.cnn = nn.Sequential(
            conv_block(1, 32, (2, 2)),     # 32 x 400
            conv_block(32, 64, (2, 2)),    # 16 x 200
            conv_block(64, 128, (2, 1)),   #  8 x 200
            conv_block(128, 128, (2, 1)),  #  4 x 200
            nn.Dropout(0.2),
        )
        self.proj = nn.Linear(128 * 4, 256)
        # LSTM: reads the 200 columns left->right and right->left
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        # one score per character, +1 for the CTC "blank"
        self.out = nn.Linear(256, num_chars + 1)

    def forward(self, x):                    # x: (B, 1, 64, 800)
        f = self.cnn(x)                      # (B, 128, 4, 200)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)   # (B, 200, 512)
        f = self.proj(f)
        f, _ = self.rnn(f)
        return self.out(f)                   # (B, 200, num_chars+1)


# ---------------------------------------------------------------------------
# 3) Turning the model's output back into text
# ---------------------------------------------------------------------------
def greedy_decode(logits: torch.Tensor, chars: str) -> list[str]:
    """Pick the best symbol at each column, merge repeats, drop blanks (index 0)."""
    best = logits.argmax(-1).cpu().numpy()   # (B, T)
    texts = []
    for row in best:
        out, prev = [], 0
        for k in row:
            if k != prev and k != 0:
                out.append(chars[k - 1])
            prev = k
        texts.append("".join(out))
    return texts


def cer(pred: str, truth: str) -> float:
    """Character Error Rate = edit distance / length of the true text."""
    d = list(range(len(truth) + 1))
    for i, p in enumerate(pred, 1):
        prev, d[0] = d[0], i
        for j, t in enumerate(truth, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (p != t))
            prev, d[j] = d[j], cur
    return d[-1] / max(1, len(truth))


# ---------------------------------------------------------------------------
# 4) Load a trained model and read a picture
# ---------------------------------------------------------------------------
def load_model(path="hand_model.pt"):
    ckpt = torch.load(path, map_location="cpu")
    model = CRNN(len(ckpt["chars"]))
    model.load_state_dict(ckpt["weights"])
    model.eval()
    return model, ckpt["chars"]


@torch.no_grad()
def read_line(model, chars, img: Image.Image) -> str:
    x = to_tensor(preprocess(img)).unsqueeze(0)
    return greedy_decode(model(x), chars)[0]


# ---------------------------------------------------------------------------
# 5) Whole pages: cut the page into lines, then read each line
#    (no AI here - just counting dark pixels in every row)
# ---------------------------------------------------------------------------
def otsu_threshold(gray: np.ndarray) -> int:
    """Find the best brightness value that separates ink from paper."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    total, sum_all = gray.size, np.dot(np.arange(256), hist)
    best_t, best_var, w_bg, sum_bg = 0, 0.0, 0.0, 0.0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0 or w_bg == total:
            continue
        sum_bg += t * hist[t]
        m_bg, m_fg = sum_bg / w_bg, (sum_all - sum_bg) / (total - w_bg)
        var = w_bg * (total - w_bg) * (m_bg - m_fg) ** 2
        if var > best_var:
            best_t, best_var = t, var
    return best_t


def remove_long_lines(ink: np.ndarray, min_len: int) -> np.ndarray:
    """Erase underlines / ruled lines: long flat runs of ink in one pixel row.
    Real letters never have a flat stroke that long."""
    ink = ink.copy()
    for y in range(ink.shape[0]):
        row = ink[y]
        if row.sum() < min_len:
            continue
        # find where runs of ink start and end in this row
        edges = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= min_len:
                ink[y, s:e] = False
    return ink


def clean_page(img: Image.Image):
    """Keep only the dark pen ink on a white background.
    Removes paper colour, ruled lines, margin lines, highlighter and underlines."""
    gray = np.array(ImageOps.autocontrast(img.convert("L")))
    ink = gray < min(otsu_threshold(gray), 170)     # True where there is dark ink

    # margin line: a column that is coloured in most rows of the page
    for x in np.where((gray < 235).mean(axis=0) > 0.6)[0]:
        ink[:, max(0, x - 2):x + 3] = False

    # underlines and ruled lines: long flat strokes
    ink = remove_long_lines(ink, max(45, gray.shape[1] // 18))

    # keep the soft grey edge right next to the ink (strokes look more natural)
    near = ink.copy()
    near[1:] |= ink[:-1]
    near[:-1] |= ink[1:]
    near[:, 1:] |= ink[:, :-1]
    near[:, :-1] |= ink[:, 1:]
    keep = ink | (near & (gray < 200))

    clean = np.where(keep, gray, 255).astype(np.uint8)   # white paper, dark ink
    return clean, ink


def split_lines(img: Image.Image) -> list[Image.Image]:
    """Cut a page into one picture per line of writing."""
    gray, ink = clean_page(img)

    # how much ink is in every row of pixels
    row_ink = ink.sum(axis=1)
    has_text = row_ink > max(2, 0.01 * ink.shape[1])

    # group neighbouring text rows into bands (= lines)
    bands, start = [], None
    for y, t in enumerate(has_text):
        if t and start is None:
            start = y
        elif not t and start is not None:
            bands.append([start, y])
            start = None
    if start is not None:
        bands.append([start, len(has_text)])

    # join bands with only a tiny gap (e.g. dots of i/j, accents)
    merged = []
    for b in bands:
        if merged and b[0] - merged[-1][1] < 6:
            merged[-1][1] = b[1]
        else:
            merged.append(b)

    # drop bands that are too thin to be text, then crop each line
    heights = [b - a for a, b in merged]
    if not heights:
        return []
    typical = float(np.median(heights))
    lines = []
    for a, b in merged:
        if b - a < 0.35 * typical:
            continue
        pad = int(0.25 * (b - a))
        top, bottom = max(0, a - pad), min(gray.shape[0], b + pad)
        cols = np.where(ink[a:b].any(axis=0))[0]    # left/right edges of the ink
        left = max(0, cols[0] - 10)
        right = min(gray.shape[1], cols[-1] + 10)
        lines.append(Image.fromarray(gray[top:bottom, left:right]))
    return lines


def tidy(text: str) -> str:
    """IAM puts spaces before punctuation ("word , word") - remove them."""
    text = re.sub(r" +([,.;:!?)])", r"\1", text)
    text = re.sub(r"\( +", "(", text)
    return re.sub(r" {2,}", " ", text).strip()


def read_page(model, chars, img: Image.Image) -> str:
    """Read a whole page: one line of text per line of writing."""
    lines = split_lines(img)
    if len(lines) <= 1:                       # already a single line
        return tidy(read_line(model, chars, img))
    return "\n".join(tidy(read_line(model, chars, line)) for line in lines)
