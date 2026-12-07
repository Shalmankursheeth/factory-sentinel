"""Clean evaluation + robustness curves. Uses last.pt (not selected on val) and drops val images with ANY near-duplicate in train."""
import pathlib, json, numpy as np, cv2
from PIL import Image
from ultralytics import YOLO
H = pathlib.Path(__file__).parent; rng = np.random.default_rng(0)
def h(p):
    a = np.asarray(Image.open(p).convert("L").resize((16, 16)), float); return (a > a.mean()).ravel()
T = np.array([h(p) for p in (H / "neu" / "train").glob("*/*.png")])
val = [p for p in sorted((H / "neu" / "val").glob("*/*.png")) if (T != h(p)).sum(1).min() > 8]
print("clean val images:", len(val), "of 288")
m = YOLO(str(H / "runs" / "neu_aug" / "weights" / "last.pt")); names = m.names
imgs = [np.asarray(Image.open(p).convert("RGB")) for p in val]; truth = [p.parent.name for p in val]
def acc(f):
    out = [f(i) for i in imgs]; pr = [names[int(r.probs.top1)] for r in m.predict(out, imgsz=200, device="cpu", verbose=False)]
    return round(float(np.mean([a == b for a, b in zip(truth, pr)])), 3)
def rot(i, a): M = cv2.getRotationMatrix2D((100, 100), a, 1); return cv2.warpAffine(i, M, (200, 200), borderMode=cv2.BORDER_REFLECT)
tests = {"clean": lambda i: i}
for s in (1, 2, 3): tests[f"blur sigma {s}"] = lambda i, s=s: cv2.GaussianBlur(i, (0, 0), s)
for s in (10, 25, 50): tests[f"noise sigma {s}"] = lambda i, s=s: np.clip(i + rng.normal(0, s, i.shape), 0, 255).astype(np.uint8)
for g in (0.4, 0.7, 1.4, 1.8): tests[f"brightness x{g}"] = lambda i, g=g: np.clip(i * g, 0, 255).astype(np.uint8)
for a in (5, 15, 30): tests[f"rotate {a} deg"] = lambda i, a=a: rot(i, a)
res = {k: acc(f) for k, f in tests.items()}
for k, v in res.items(): print(f"{k:18s} {v:.3f}")
(H / "robustness_aug.json").write_text(json.dumps({"clean_val_images": len(val), "accuracy": res}, indent=2))
