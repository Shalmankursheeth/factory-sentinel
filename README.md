# Factory Sentinel — industrial AI toolkit (vision, measurement, edge, reliability)

Four small, runnable projects. **Simulated data is labelled as such; real public data is labelled CWRU.** Run each from this folder.

| Folder | What it shows | Run | Verified result |
|---|---|---|---|
| `measure/` | Camera calibration (12 chessboard views), undistortion, sub-pixel width/hole measurement, master-part offset, ±0.1 mm tolerance verdicts | `python measure/measure.py` | Reprojection error 0.055 px. Width error 5.5 mm uncalibrated -> <0.01 mm calibrated. 6/6 verdicts correct (simulated, noisy render). |
| `edge/` | Train CNN, export ONNX, parity check, int8 static quantisation, latency benchmark | `python edge/train_export.py` | Val acc 99.5% (simulated). ONNX matches PyTorch to 1e-5, 5.7x faster on CPU. int8: 3x smaller, 98.4% agreement. |
| `api/` | FastAPI + SQLAlchemy/SQLite service, human-review status, Dockerfile | `python api/test_api.py` | 20/20 correct on simulated parts; error paths tested. **Dockerfile not built (Docker not running here).** |
| root | Anomaly detection (train on good parts only), failure prediction, approval-gated tickets | `python run_demo.py` | Simulated only; not evidence of real accuracy. |
| `bench_cwru*.py` | Real bearing data (CWRU) | `python bench_cwru_hard.py` | 99.2% across load change. **71-80% across fault size, and 47% of faults missed in one rotation.** Envelope features tried, did not help. |

## Inspection station (the product) - `station/`
Web UI + FastAPI + SQL + ONNX. Upload a steel-surface photo -> defect class, confidence, decision, latency; upload a photo with a scale chessboard -> measured width/length vs nominal +- tolerance. Low-confidence or too-coarse measurements go to a human; every decision is stored and a reject signal file is written (stand-in for a PLC output).
Run: `python station/test_station.py` (tested: 24/24 defect classes correct on held-out steel images, error paths covered). `docker compose up` builds it - **not yet built or run: Docker was not running here**.
Known limits: the steel model has only defect classes (the NEU data has no defect-free images), so every confident prediction is a REJECT; a real line needs a 'good' class or an anomaly stage.

## Real-data detection results
- Steel surface classifier (NEU, YOLOv8n-cls): 100% clean. Original model fell to 14.5% under mild noise; retraining with noise/blur augmentation gave 99-100% on blur/noise, partly carrying over to unseen JPEG / motion-blur / salt-and-pepper (59-99%). Feature-shift + input-quality gates cut wrong answers under unseen shifts but cost coverage and did not remove them. See `yolo/*.json`.

## PCB defect box detector - `detect/`
YOLOv8n, 25 epochs, 800 px, CPU, on 693 PCB images (555 train / 138 val, 6 classes, MIT licence). Final-epoch weights, no checkpoint picked on val:
mAP50 0.890, mAP50-95 0.461, precision 0.927, recall 0.832; ~142 ms/image on CPU (PyTorch). Per-class AP50: missing_hole .995, short .921, spurious_copper .904, open_circuit .858, mouse_bite .830, spur .829.
Limits: the defects were added digitally onto real board photos (not real production defects); mAP50-95 is much lower than mAP50, i.e. boxes are loose on tiny defects; ~17% of defects are missed; ONNX exported (11.7 MB) but its speed and parity not yet checked; training was interrupted once and resumed from the epoch-19 checkpoint.

## 3D vision - `vision3d/stereo_height.py`
Stereo disparity (OpenCV SGBM) -> depth -> height of a raised block above a table. Pairs are RENDERED with known geometry (f=1200 px, baseline 60 mm, 400 mm working distance). Height error within ~0.7 mm for 2-40 mm blocks; 1 px of disparity = 2.2 mm, so this is sub-pixel matching. Perfectly rectified, well-textured, no occlusion: real hardware will be worse. (My first run read ~0 height: I measured in the wrong image frame - the matcher was right, my window was wrong.)

## Acoustic-style anomaly detection - `acoustic/`
Log-mel autoencoder trained on healthy machine signals only (real CWRU vibration at 12 kHz, treated as audio); faults never seen in training.
- `anomaly.py`: trained at ONE load -> 100% false alarms on healthy at other loads (AUROC 1.000 hid this - ranking fine, threshold useless across loads).
- `anomaly_multiload.py`: trained on healthy at 3 loads -> all 12 fault recordings detected, false alarms 0-18% on held-out healthy. Only 57 healthy test clips, same machine and loads, adjacent time; CWRU faults are loud and easy. No test on a different machine yet.

## Honest limitations
- Defect and measurement images are rendered, not photographed. Real lighting, lens and part variation are the hard part.
- CWRU has one recording per fault: it can't show generalisation to other machines.
- No real-defect-image benchmark yet (MVTec AD is non-commercial licence; needs your acceptance).
