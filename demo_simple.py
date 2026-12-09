"""
demo_simple.py - the simplest demo: open a picture, the model reads it.

Run:  python demo_simple.py
"""
import tkinter as tk
from tkinter import filedialog

from PIL import Image, ImageTk

from model import load_model, read_page

# ---- colours (dark theme) ----
BG = "#1e1e1e"
PANEL = "#2d2d2d"
TEXT = "#e6e6e6"
MUTED = "#9a9a9a"
ACCENT = "#3a7bd5"
FONT = "Segoe UI"

model, chars = load_model("hand_model.pt")


def open_image():
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not path:
        return
    img = Image.open(path)

    # show the picture
    preview = img.convert("L")
    preview.thumbnail((900, 260))
    photo = ImageTk.PhotoImage(preview)
    img_label.config(image=photo, height=photo.height())
    img_label.image = photo

    # run the model and show what it read
    result.delete("1.0", tk.END)
    result.insert("1.0", read_page(model, chars, img))   # page or single line


root = tk.Tk()
root.title("Handwriting Recognition")
root.geometry("980x780")
root.configure(bg=BG)

# title: top-left corner
tk.Label(root, text="Handwriting Recognition", bg=BG, fg=TEXT, anchor="w",
         font=(FONT, 16, "bold")).pack(fill=tk.X, padx=30, pady=(18, 0))

# button: bottom-right corner (packed before the boxes so it stays at the bottom)
bottom = tk.Frame(root, bg=BG)
bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=30, pady=20)
tk.Button(bottom, text="Open image", command=open_image, width=20,
          bg=ACCENT, fg="white", activebackground="#2f66b3", activeforeground="white",
          relief="flat", font=(FONT, 11, "bold"), cursor="hand2", pady=8).pack(side=tk.RIGHT)

# middle: picture, then what the model read
img_label = tk.Label(root, bg=PANEL, fg=MUTED, text="(picture shows here)",
                     font=(FONT, 10), height=12)
img_label.pack(fill=tk.X, padx=30, pady=(16, 0))

tk.Label(root, text="Model read:", bg=BG, fg=MUTED, anchor="w",
         font=(FONT, 10)).pack(fill=tk.X, padx=30, pady=(14, 4))
result = tk.Text(root, height=10, font=("Consolas", 13), bg=PANEL, fg=TEXT,
                 insertbackground=TEXT, relief="flat", padx=10, pady=8)
result.pack(fill=tk.X, padx=30)

root.mainloop()
