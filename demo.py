"""
demo.py - window to try our handwriting model (full version).

Run:  python demo.py

Buttons (left side):
  Open image          -> pick a photo/scan of ONE handwritten line
  Random test sample  -> a line from the IAM test set the model never saw
  Save text           -> save what the model read to a .txt file
"""
import random
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from model import load_model, read_line, read_page

# ---- colours (dark theme) ----
BG = "#1e1e1e"        # window background
SIDE = "#252526"      # left sidebar
PANEL = "#2d2d2d"     # boxes
TEXT = "#e6e6e6"      # normal text
MUTED = "#9a9a9a"     # grey text
ACCENT = "#3a7bd5"    # buttons
FONT = "Segoe UI"

model, chars = load_model("hand_model.pt")
test_set = None   # loaded only when you press "Random test sample"


# ----------------------------------------------------------------- actions
def show(img, real_text="", page=False):
    # show the picture (scaled to fit the box)
    preview = img.convert("L")
    preview.thumbnail((860, 260))    # max preview size (keeps the shape)
    photo = ImageTk.PhotoImage(preview)
    img_label.config(image=photo, height=photo.height())
    img_label.image = photo

    # run the model
    result.delete("1.0", tk.END)
    text = read_page(model, chars, img) if page else read_line(model, chars, img)
    result.insert("1.0", text)
    truth.config(text=real_text if real_text else "-")


def open_image():
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if path:
        show(Image.open(path), page=True)   # a page or a single line


def random_sample():
    global test_set
    if test_set is None:
        status.config(text="Loading test set...")
        root.update()
        from datasets import load_dataset
        test_set = load_dataset("Teklia/IAM-line")["test"]
        status.config(text="")
    s = test_set[random.randrange(len(test_set))]
    show(s["image"], s["text"])


def save_text():
    path = filedialog.asksaveasfilename(defaultextension=".txt",
                                        filetypes=[("Text", "*.txt")])
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(result.get("1.0", tk.END).strip())
        messagebox.showinfo("Saved", f"Saved to {path}")


# ----------------------------------------------------------------- helpers
def button(parent, text, command):
    return tk.Button(parent, text=text, command=command,
                     bg=ACCENT, fg="white", activebackground="#2f66b3",
                     activeforeground="white", relief="flat", anchor="w",
                     font=(FONT, 10, "bold"), cursor="hand2", padx=12, pady=8)


def section_title(parent, text):
    tk.Label(parent, text=text.upper(), bg=BG, fg=MUTED, anchor="w",
             font=(FONT, 9, "bold")).pack(fill=tk.X, pady=(16, 6))


# ----------------------------------------------------------------- window
root = tk.Tk()
root.title("Handwriting Recognition Demo")
root.geometry("1180x780")
root.configure(bg=BG)

# left sidebar: title + buttons + model info
side = tk.Frame(root, bg=SIDE, width=230)
side.pack(side=tk.LEFT, fill=tk.Y)
side.pack_propagate(False)

tk.Label(side, text="Handwriting\nRecognition", bg=SIDE, fg=TEXT, justify="left",
         anchor="w", font=(FONT, 15, "bold")).pack(fill=tk.X, padx=18, pady=(20, 18))

button(side, "Open image", open_image).pack(fill=tk.X, padx=18, pady=4)
button(side, "Random test sample", random_sample).pack(fill=tk.X, padx=18, pady=4)
button(side, "Save text", save_text).pack(fill=tk.X, padx=18, pady=4)

status = tk.Label(side, text="", bg=SIDE, fg=ACCENT, anchor="w", font=(FONT, 9))
status.pack(fill=tk.X, padx=18, pady=8)

tk.Label(side, text="Model: CRNN (CNN + BiLSTM + CTC)\nTrained from scratch on IAM-line",
         bg=SIDE, fg=MUTED, justify="left", anchor="w",
         font=(FONT, 8)).pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=18)

# right side: picture, then result, then real text
main = tk.Frame(root, bg=BG)
main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=24, pady=8)

section_title(main, "Input image")
img_label = tk.Label(main, bg=PANEL, fg=MUTED, text="(picture shows here)",
                     font=(FONT, 10), height=12)
img_label.pack(fill=tk.X)

section_title(main, "Model read (you can edit it)")
result = tk.Text(main, height=10, font=("Consolas", 13), bg=PANEL, fg=TEXT,
                 insertbackground=TEXT, relief="flat", padx=10, pady=8)
result.pack(fill=tk.X)

section_title(main, "Real text (test samples only)")
truth = tk.Label(main, text="-", bg=BG, fg=TEXT, anchor="w", font=(FONT, 11))
truth.pack(fill=tk.X)

root.mainloop()
