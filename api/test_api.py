import io, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from PIL import Image
from fastapi.testclient import TestClient
from data import part
import app as A
c = TestClient(A.app)
def png(a): b = io.BytesIO(); Image.fromarray((a * 255).astype(np.uint8)).save(b, "PNG"); return b.getvalue()
def test_flow():
    r = np.random.default_rng(99); ok = 0
    for d in [None, "scratch", "dent", "crack"] * 5:
        j = c.post("/inspect", files={"file": ("p.png", png(part(r, d)[0]), "image/png")}).json(); ok += j["verdict"] == (d or "good")
    assert ok >= 18, ok
    assert c.get("/health").json() == {"ok": True}
    bad = [x for x in c.get("/inspections").json() if x["status"] == "PENDING_REVIEW"][0]
    assert c.post(f"/inspections/{bad['id']}/approve").json()["status"] == "REVIEWED_BY_HUMAN"
    assert c.post("/inspect", files={"file": ("x.txt", b"nope", "text/plain")}).status_code == 400
    assert c.post("/inspections/99999/approve").status_code == 404
    print("api ok, correct verdicts:", ok, "/ 20")
if __name__ == "__main__": test_flow()
