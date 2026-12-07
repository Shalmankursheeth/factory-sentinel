"""Fine-tune a pretrained YOLO classifier on real NEU steel-surface defects; report honest per-class metrics; export ONNX."""
import json, pathlib, numpy as np
from ultralytics import YOLO
H = pathlib.Path(__file__).parent
m = YOLO("yolov8n-cls.pt")
m.train(data=str(H / "neu_aug"), epochs=20, imgsz=200, batch=32, device="cpu", project=str(H / "runs"), name="neu_aug", exist_ok=True, seed=0, workers=0, verbose=False)
best = YOLO(str(H / "runs" / "neu_aug" / "weights" / "best.pt"))
classes = best.names; val = sorted((H / "neu" / "val").glob("*/*.png"))
truth = [p.parent.name for p in val]; pred = [classes[int(r.probs.top1)] for r in best.predict([str(p) for p in val], imgsz=200, device="cpu", verbose=False)]
names = sorted(set(truth)); cm = np.zeros((len(names), len(names)), int)
for t, p in zip(truth, pred): cm[names.index(t), names.index(p)] += 1
res = {"val_images": len(val), "accuracy": round(float(np.mean([t == p for t, p in zip(truth, pred)])), 4), "classes": names,
       "per_class_recall": {n: round(float(cm[i, i] / cm[i].sum()), 3) for i, n in enumerate(names)}, "confusion_matrix": cm.tolist()}
print(json.dumps(res, indent=2)); (H / "results_aug.json").write_text(json.dumps(res, indent=2))
best.export(format="onnx", imgsz=200, opset=17, simplify=False)
