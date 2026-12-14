"""export_onnx.py - converts hand_model.pt to docs/hand_model.onnx so the website can run it in the browser.
Run:  pip install onnx onnxruntime   then   python export_onnx.py"""
import sys, json, torch, numpy as np, onnxruntime as ort
sys.path.insert(0, ".")
from model import load_model
model, chars = load_model("hand_model.pt")
x = torch.rand(1,1,64,800)
torch.onnx.export(model, x, "docs/hand_model.onnx", input_names=["image"], output_names=["logits"],
                  opset_version=17, dynamo=False)
json.dump(chars, open("docs/chars.json","w"))
s = ort.InferenceSession("docs/hand_model.onnx")
a = s.run(None, {"image": x.numpy()})[0]
with torch.no_grad(): b = model(x).numpy()
print("max diff", np.abs(a-b).max(), a.shape, len(chars))
