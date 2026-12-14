# Handwriting Recognition: Exam Digitization

A handwriting recognition model **built and trained from scratch** (no pretrained models) that reads handwritten pages, such as exams and lecture notes, and turns them into editable text.

```
page photo → clean the page → cut into lines → CNN → BiLSTM → CTC → text
```

## Try it online

**https://dontaskme848-web.github.io/handwritingexam/**: open a photo of a handwritten page and the model reads it. It runs fully in the browser (the `docs/` folder), using the same model converted to ONNX with `export_onnx.py`. **Random test sample** pulls a random line from the IAM test set (via the Hugging Face dataset API), reads it, and shows the real text and the CER.

## Results

| Test | Character Error Rate (CER) | ≈ Characters correct |
|---|---|---|
| IAM validation set (976 lines) | **6.9%** | 93% |
| Handwritten history exam page | **2.7%** | 97% |
| Handwritten lecture notes (thin slanted pen, highlighter, symbols) | **19.7%** | 80% |

CER = (letters added + removed + changed to fix the output) ÷ length of the real text. Lower is better.

Example on a full exam page:
```
History exam - section B
Britain had accessible coal and iron, capital from
trade, and a growing workforce. New machines
made factory production faster, while canals and
railways helped move raw materials and finished
...
```

## How it works

1. **Clean the page.** Keep only the dark pen ink on a white background. Ruled lines, the margin line, highlighter and underlines are removed.
2. **Cut into lines.** Count the ink in every row of pixels. Rows with ink are text, and empty rows are gaps between lines.
3. **CNN.** 4 convolution blocks find pen strokes and turn each line (64 × 800 px) into 200 vertical slices.
4. **BiLSTM.** Reads the slices left→right and right→left, so every slice knows its neighbours.
5. **CTC.** Lets the model learn from just *(picture, sentence)* pairs, without knowing where each letter is. Decoding: take the best symbol per slice, merge repeats, remove blanks.

The model has about 1.2M parameters, was trained for 30 epochs on the CPU, and has an 80-symbol output (79 characters + blank).

## Dataset

[IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) (`Teklia/IAM-line`), handwritten English lines from the IAM Handwriting Database:

| Split | Lines | Used for |
|---|---|---|
| train | 6,482 | training |
| validation | 976 | picking the best epoch |
| test | 2,915 | demo "random test sample" |

## Files

| File | What it is |
|---|---|
| `model.py` | The CRNN model, page cleaning, line splitting, decoding |
| `train.py` | Training script (CTC loss, AdamW, OneCycle) |
| `demo.py` | Full demo app: open image, random test sample, save text |
| `demo_simple.py` | Simple demo: open image only |
| `hand_model.pt` | Trained weights (best validation CER 6.9%) |
| `train_log.txt` | Full training log, epoch by epoch |
| `Handwriting Recognition Manual.pdf` | Beginner-friendly manual |
| `*.bat` | Double-click launchers for Windows |

## Run it

```bash
pip install -r requirements.txt
python demo_simple.py        # open a picture and read it
python demo.py               # full demo
python train.py              # train again from scratch (~4 h on CPU)
python train.py --limit 300  # quick test
```

## Limitations

- It is trained only on IAM, so very different handwriting (thin slanted pens, symbols like `->`, `=`, `|`, bullets) is read less accurately.
- It outputs plain lines of text. It does not yet detect questions, answers or page structure.
- Next step: data augmentation (random slant, stroke thickness, stretching) to handle more writing styles.
