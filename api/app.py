"""Inspection service: POST an image -> ONNX verdict -> stored in SQL. Model trained on SIMULATED parts (demo)."""
import io, os, datetime as dt, numpy as np
from fastapi import FastAPI, UploadFile, HTTPException, Depends
from PIL import Image
import onnxruntime as ort
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, select
from sqlalchemy.orm import declarative_base, sessionmaker, Session

CLASSES = ["good", "scratch", "dent", "crack"]
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///inspections.db"), connect_args={"check_same_thread": False} if os.getenv("DATABASE_URL", "sqlite").startswith("sqlite") else {})
Base = declarative_base(); SessionLocal = sessionmaker(engine)
class Inspection(Base):
    __tablename__ = "inspections"
    id = Column(Integer, primary_key=True); at = Column(DateTime, default=dt.datetime.utcnow)
    filename = Column(String); verdict = Column(String); confidence = Column(Float); status = Column(String, default="PENDING_REVIEW")
Base.metadata.create_all(engine)
sess = ort.InferenceSession(os.path.join(os.path.dirname(__file__), "model.onnx"), providers=["CPUExecutionProvider"])
app = FastAPI(title="Factory Sentinel inspection API")
def db():
    with SessionLocal() as s: yield s

@app.get("/health")
def health(): return {"ok": True}

@app.post("/inspect")
async def inspect(file: UploadFile, s: Session = Depends(db)):
    try: img = Image.open(io.BytesIO(await file.read())).convert("L").resize((64, 64))
    except Exception: raise HTTPException(400, "not a readable image")
    x = (np.asarray(img, np.float32) / 255)[None, None]
    z = sess.run(None, {"image": x})[0][0]; p = np.exp(z - z.max()); p /= p.sum(); k = int(p.argmax())
    row = Inspection(filename=file.filename, verdict=CLASSES[k], confidence=float(p[k]), status="OK" if k == 0 else "PENDING_REVIEW")
    s.add(row); s.commit(); s.refresh(row)
    return {"id": row.id, "verdict": row.verdict, "confidence": round(row.confidence, 3), "status": row.status}

@app.get("/inspections")
def listing(s: Session = Depends(db)):
    return [dict(id=r.id, at=r.at.isoformat(), file=r.filename, verdict=r.verdict, status=r.status) for r in s.scalars(select(Inspection).order_by(Inspection.id.desc()).limit(50))]

@app.post("/inspections/{iid}/approve")
def approve(iid: int, s: Session = Depends(db)):
    r = s.get(Inspection, iid)
    if not r: raise HTTPException(404, "no such inspection")
    r.status = "REVIEWED_BY_HUMAN"; s.commit(); return {"id": iid, "status": r.status}
