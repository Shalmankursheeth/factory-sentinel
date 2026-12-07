"""Train a small CNN on SIMULATED parts, export ONNX, check parity, benchmark PyTorch vs ONNX Runtime (fp32 and int8)."""
import sys, time, json, pathlib, numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from data import part
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationDataReader
torch.manual_seed(0); H = pathlib.Path(__file__).parent
CL = ["good", "scratch", "dent", "crack"]
def make(n, seed):
    r = np.random.default_rng(seed); X, y = [], []
    for i in range(n):
        k = i % 4; X.append(part(r, None if k == 0 else CL[k])[0]); y.append(k)
    return torch.tensor(np.array(X), dtype=torch.float32)[:, None], torch.tensor(y)
Xtr, ytr = make(1600, 10); Xva, yva = make(400, 11)
class Center(nn.Module):
    def forward(self, x): return x - x.mean(dim=(1, 2, 3), keepdim=True)
net = nn.Sequential(Center(), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 4))
opt = torch.optim.Adam(net.parameters(), 2e-3)
for ep in range(20):
    perm = torch.randperm(len(Xtr)); net.train()
    for i in range(0, len(perm), 64):
        b = perm[i:i+64]; opt.zero_grad(); nn.functional.cross_entropy(net(Xtr[b]), ytr[b]).backward(); opt.step()
net.eval(); acc = (net(Xva).argmax(1) == yva).float().mean().item(); print(f"val accuracy (simulated): {acc:.3f}")
torch.onnx.export(net, Xva[:1], H / "model.onnx", input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "n"}}, dynamo=False)
class Reader(CalibrationDataReader):
    def __init__(self): self.it = iter([{"image": Xtr[i:i+1].numpy()} for i in range(0, 200, 4)])
    def get_next(self): return next(self.it, None)
quantize_static(str(H / "model.onnx"), str(H / "model_int8.onnx"), Reader(), quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
x = Xva[:64].numpy(); ref = net(Xva[:64]).detach().numpy(); out = {"val_accuracy": round(acc, 3)}
for name in ("model", "model_int8"):
    s = ort.InferenceSession(str(H / f"{name}.onnx"), providers=["CPUExecutionProvider"]); o = s.run(None, {"image": x})[0]
    out[name + "_max_abs_diff_vs_torch"] = float(np.abs(o - ref).max()); out[name + "_agree_pct"] = float((o.argmax(1) == ref.argmax(1)).mean())
    out[name + "_size_kb"] = round((H / f"{name}.onnx").stat().st_size / 1024, 1)
    one = x[:1]; t = time.perf_counter()
    for _ in range(300): s.run(None, {"image": one})
    out[name + "_ms_per_image"] = round((time.perf_counter() - t) / 300 * 1000, 3)
t = time.perf_counter()
with torch.no_grad():
    for _ in range(300): net(Xva[:1])
out["torch_ms_per_image"] = round((time.perf_counter() - t) / 300 * 1000, 3)
print(json.dumps(out, indent=2)); (H / "results.json").write_text(json.dumps(out, indent=2))
