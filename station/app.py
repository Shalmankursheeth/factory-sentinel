"""Inspection station: photo in -> defect class (ONNX YOLO) / size check (OpenCV) -> SQL record -> reject signal -> human review."""
import io, os, sys, time, json, pathlib, datetime as dt, tempfile
import numpy as np, onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, UploadFile, Form, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, select
from sqlalchemy.orm import declarative_base, sessionmaker, Session
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "real_measure")); from measure_photos import measure as measure_photo
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
MIN_CONF = float(os.getenv("MIN_CONFIDENCE", "0.90"))            # below this a person must look
db_url = os.getenv("DATABASE_URL", f"sqlite:///{HERE / 'station.db'}")
engine = create_engine(db_url, connect_args={"check_same_thread": False} if db_url.startswith("sqlite") else {})
Base = declarative_base(); Session_ = sessionmaker(engine)
class Record(Base):
    __tablename__ = "records"
    id = Column(Integer, primary_key=True); at = Column(DateTime, default=dt.datetime.utcnow); kind = Column(String)   # defect | dimension
    filename = Column(String); result = Column(String); confidence = Column(Float); detail = Column(Text); latency_ms = Column(Float)
    decision = Column(String); review = Column(String, default="NONE")                                                 # decision: PASS | REJECT | NEEDS_REVIEW
Base.metadata.create_all(engine)
sess = ort.InferenceSession(str(HERE / "steel.onnx"), providers=["CPUExecutionProvider"]); IN = sess.get_inputs()[0].name
SIGNAL = pathlib.Path(os.getenv("REJECT_SIGNAL", HERE / "reject_signal.json"))
app = FastAPI(title="Inspection Station")
def db():
    with Session_() as s: yield s
def emit(rec):                                                   # stand-in for a PLC output (Modbus/GPIO would replace this)
    SIGNAL.write_text(json.dumps({"id": rec.id, "reject": rec.decision == "REJECT", "needs_review": rec.decision == "NEEDS_REVIEW", "at": rec.at.isoformat()}))
def img_of(data):
    try: return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception: raise HTTPException(400, "not a readable image")

@app.get("/")
def home(): return FileResponse(HERE / "index.html")
@app.get("/health")
def health(): return {"ok": True, "model": "steel.onnx", "min_confidence": MIN_CONF}

@app.post("/inspect")
async def inspect(file: UploadFile, s: Session = Depends(db)):
    im = img_of(await file.read()); x = (np.asarray(im.resize((224, 224)), np.float32) / 255).transpose(2, 0, 1)[None]
    t = time.perf_counter(); z = sess.run(None, {IN: x})[0][0]; ms = (time.perf_counter() - t) * 1000
    # Ultralytics classification ONNX already outputs probabilities (sum 1); only softmax if given raw logits
    if abs(float(z.sum()) - 1) < 1e-3 and z.min() >= 0: p = z
    else: p = np.exp(z - z.max()); p /= p.sum()
    k = int(p.argmax()); conf = float(p[k])
    top = sorted(zip(CLASSES, p.tolist()), key=lambda a: -a[1])[:3]
    rec = Record(kind="defect", filename=file.filename, result=CLASSES[k], confidence=conf, latency_ms=ms, detail=json.dumps(top),
                 decision="NEEDS_REVIEW" if conf < MIN_CONF else "REJECT")     # every class here is a defect type; this model has no 'good' class
    s.add(rec); s.commit(); s.refresh(rec); emit(rec)
    return {"id": rec.id, "result": rec.result, "confidence": round(conf, 3), "decision": rec.decision, "latency_ms": round(ms, 1), "top3": top}

@app.post("/measure")
async def measure(file: UploadFile, nominal_width_mm: float = Form(...), nominal_length_mm: float = Form(...), tol_mm: float = Form(0.1),
                  cols: int = Form(7), rows: int = Form(5), square_mm: float = Form(10.0), s: Session = Depends(db)):
    data = await file.read(); img_of(data)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f: f.write(data); path = f.name
    t = time.perf_counter()
    try: m = measure_photo(path, (cols, rows), square_mm)
    finally: os.unlink(path)
    ms = (time.perf_counter() - t) * 1000
    if m is None: raise HTTPException(422, "scale chessboard or part not found in photo")
    dw, dl = m["width_mm"] - nominal_width_mm, m["length_mm"] - nominal_length_mm
    ok = abs(dw) <= tol_mm and abs(dl) <= tol_mm; res_px = 1 / m["px_per_mm"]
    # if one pixel is bigger than the tolerance the verdict is not trustworthy -> send to a person
    decision = "NEEDS_REVIEW" if res_px > tol_mm else ("PASS" if ok else "REJECT")
    rec = Record(kind="dimension", filename=file.filename, result=f"W {m['width_mm']:.2f} L {m['length_mm']:.2f} mm", confidence=None, latency_ms=ms,
                 detail=json.dumps({"dw": round(dw, 3), "dl": round(dl, 3), "tol": tol_mm, "mm_per_px": round(res_px, 3)}), decision=decision)
    s.add(rec); s.commit(); s.refresh(rec); emit(rec)
    return {"id": rec.id, "width_mm": round(m["width_mm"], 3), "length_mm": round(m["length_mm"], 3), "dw": round(dw, 3), "dl": round(dl, 3),
            "mm_per_px": round(res_px, 3), "decision": decision, "note": "resolution coarser than tolerance: needs review" if res_px > tol_mm else ""}

@app.get("/records")
def records(s: Session = Depends(db)):
    return [dict(id=r.id, at=r.at.isoformat(timespec="seconds"), kind=r.kind, file=r.filename, result=r.result, confidence=r.confidence,
                 decision=r.decision, review=r.review, latency_ms=round(r.latency_ms or 0, 1)) for r in s.scalars(select(Record).order_by(Record.id.desc()).limit(100))]

@app.post("/records/{rid}/review")
def review(rid: int, action: str = Form(...), s: Session = Depends(db)):
    if action not in ("CONFIRMED", "OVERRIDDEN_PASS", "OVERRIDDEN_REJECT"): raise HTTPException(400, "bad action")
    r = s.get(Record, rid)
    if not r: raise HTTPException(404, "no such record")
    r.review = action; s.commit(); return {"id": rid, "review": action}

@app.get("/stats")
def stats(s: Session = Depends(db)):
    rows = list(s.scalars(select(Record))); n = len(rows)
    return {"total": n, **{d: sum(r.decision == d for r in rows) for d in ("PASS", "REJECT", "NEEDS_REVIEW")},
            "median_latency_ms": round(float(np.median([r.latency_ms for r in rows])), 1) if rows else None}
