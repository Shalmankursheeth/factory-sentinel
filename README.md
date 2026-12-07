# Factory Sentinel

**An industrial inspection toolkit: find defects, measure parts (2D and 3D), check them against tolerance, and send doubtful cases to a person. Runs on a CPU, deploys as ONNX.**

Built by [Shalman](https://github.com/Shalmankursheeth) · Python · OpenCV · PyTorch / YOLO · ONNX Runtime · FastAPI · SQL · Docker

Everything here is measured, and every limit is written down. Data that is simulated is labelled **simulated**; data from public benchmarks is named.

---

## How the pieces connect

```mermaid
flowchart LR
    CAM[Camera / photo] --> CAL[Calibration<br/>OpenCV]
    CAL --> DET[Defect detection<br/>YOLO classifier + box detector]
    CAL --> MEAS[2D measurement<br/>sub-pixel, mm]
    CAL --> S3D[3D height<br/>stereo depth]
    DET --> DEC{Decision}
    MEAS --> DEC
    S3D --> DEC
    DEC -->|confident| OUT[PASS / REJECT signal]
    DEC -->|unsure or too coarse| REV[Human review]
    OUT --> DB[(SQL records)]
    REV --> DB
    DB --> UI[Web dashboard]
    SND[Machine sound / vibration<br/>anomaly detection] -.-> DEC
```

The **inspection station** (`station/`) wires the defect, measurement and review stages into one working web app. The 3D, sound and PCB modules are separate, tested components.

---

## Results at a glance

| Module | What it does | Result | Data |
|---|---|---|---|
| **Steel defect classifier** (`yolo/`) | YOLOv8n, 6 defect classes | 100% clean. Collapsed to **14.5% under mild noise**, fixed to **99–100%** by noise/blur training | Real (NEU, 1,440 images) |
| **PCB defect detector** (`detect/`) | YOLOv8n boxes, 6 classes | **mAP50 0.89**, precision 0.93, recall 0.83 | Real boards, synthetic defects (693 images) |
| **Inspection station** (`station/`) | Web UI + FastAPI + SQL + ONNX | 24/24 held-out images correct, 5–7 ms per image on CPU | Real steel images |
| **2D measurement** (`measure/`) | Calibration + sub-pixel edges | Width error 5.5 mm → **under 0.01 mm**; 6/6 verdicts correct at ±0.1 mm | Simulated |
| **3D height** (`vision3d/`) | Stereo depth → height of a raised feature | Within **~0.7 mm** over 2–40 mm | Simulated |
| **Edge inference** (`edge/`) | PyTorch → ONNX → int8 | ONNX matches PyTorch to 1e-5, **5.7× faster**; int8 is 3× smaller at 98.4% agreement | Simulated |
| **Sound / vibration anomaly** (`acoustic/`) | Autoencoder trained on healthy machines only | All 12 fault recordings detected, 0–18% false alarms | Real (CWRU) |
| **Bearing fault diagnosis** | Classifier on vibration | 99.2% across a load change; **71–80% across unseen fault sizes** | Real (CWRU) |

## Problems found and fixed (the part worth reading)

- **Noise collapse.** The steel model scored 100% on clean images but 14.5% under mild sensor noise. Training on synthetic noise and blur raised it to 99–100%, and part of that carried over to unseen JPEG, motion-blur and salt-and-pepper corruption (59–99%).
- **Silent double softmax.** The inspection station sent every result to manual review because the exported model already returned probabilities and my code applied softmax again. The stats page exposed it.
- **Pixel limit vs tolerance.** Whole-pixel edges (0.125 mm per pixel) wrongly failed good parts against a ±0.1 mm tolerance. Sub-pixel edge fitting fixed it, and the station now refuses to auto-judge when one pixel is larger than the tolerance.
- **A perfect score that hid a failure.** The sound detector scored AUROC 1.000 yet false-alarmed on 100% of healthy clips at other loads. Training across loads fixed it.
- **Wrong measuring window in 3D.** The first stereo run read zero height. The matcher was right; I was measuring in the wrong image frame.

## Honest limits

- Most images are public datasets or rendered, **not from my own camera**. Real-photo validation is the next step (`real_measure/` is ready for it).
- PCB defects were added digitally to real board photos, not captured from production.
- The steel data has no defect-free class, so a real line needs a "good" class or an anomaly stage.
- Test sets are small (138–270 images; 57 healthy sound clips).
- Docker: the station image builds (746 MB) and was tested running: health, web UI, defect inspection (4 ms) and measurement all respond. Not deployed to any cloud.
- No TensorRT or edge-device benchmark; only ONNX on a laptop CPU.

## Run it

```bash
python station/test_station.py     # inspection station end-to-end test (needs the steel images: see DATA.md)
python measure/measure.py          # calibration and measurement
python vision3d/stereo_height.py   # stereo height
python edge/train_export.py        # train, export ONNX, benchmark

docker build -f station/Dockerfile -t inspection-station .   # run from the repo root
docker run -p 8000:8000 inspection-station                   # then open http://localhost:8000
```

Datasets are not included. See [DATA.md](DATA.md) for download links and licences.

## Layout

`station/` web app and API · `yolo/` steel classifier and robustness tests · `detect/` PCB detector · `measure/` and `real_measure/` calibration and measurement (the latter for real photos) · `vision3d/` stereo height · `edge/` ONNX and int8 · `acoustic/` sound anomaly · `api/` small API demo
