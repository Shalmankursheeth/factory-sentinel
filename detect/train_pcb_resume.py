"""YOLOv8n box detector on PCB defects (synthetic defects on real boards, MIT). Evaluates the FINAL epoch, not a val-selected checkpoint."""
import json, pathlib
from ultralytics import YOLO
H = pathlib.Path(__file__).parent
m = YOLO(str(H / "runs" / "pcb" / "weights" / "last.pt"))
m.train(resume=True)
_unused = dict(data=str(H / "pcb" / "data.yaml"), epochs=25, imgsz=800, batch=8, device="cpu", project=str(H / "runs"), name="pcb", exist_ok=True, seed=0, workers=0, verbose=False, plots=False, patience=100)
last = YOLO(str(H / "runs" / "pcb" / "weights" / "last.pt"))
r = last.val(data=str(H / "pcb" / "data.yaml"), imgsz=800, device="cpu", verbose=False, plots=False)
res = {"model": "yolov8n, 25 epochs, imgsz 800, final epoch", "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
       "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
       "per_class_AP50": {r.names[int(c)]: round(float(a), 4) for c, a in zip(r.box.ap_class_index, r.box.ap50)},
       "speed_ms_per_image": {k: round(float(v), 1) for k, v in r.speed.items()}}
print(json.dumps(res, indent=2)); (H / "results.json").write_text(json.dumps(res, indent=2))
last.export(format="onnx", imgsz=800, opset=17)
