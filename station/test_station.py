import io, sys, pathlib, os, tempfile
os.environ["DATABASE_URL"] = "sqlite:///" + str(pathlib.Path(tempfile.mkdtemp()) / "t.db"); os.environ["REJECT_SIGNAL"] = str(pathlib.Path(tempfile.mkdtemp()) / "sig.json")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from fastapi.testclient import TestClient
import app as A
c = TestClient(A.app); ROOT = pathlib.Path(__file__).parent.parent
def test_all():
    assert c.get("/health").json()["ok"]; assert "Inspection Station" in c.get("/").text
    vals = sorted((ROOT / "yolo/neu/val").glob("*/*.png"))[::12][:24]; right = 0
    for p in vals:
        j = c.post("/inspect", files={"file": (p.name, p.read_bytes(), "image/png")}).json(); right += j["result"] == p.parent.name
    print("defect class correct:", right, "/", len(vals)); assert right >= 22
    fx = ROOT / "real_measure/fixture"; import csv
    t = {r["file"]: r for r in csv.DictReader(open(fx / "truth.csv"))}; agree = 0
    for name, r in list(t.items())[:6]:
        j = c.post("/measure", files={"file": (name, (fx / name).read_bytes(), "image/png")},
                   data={"nominal_width_mm": r["width_mm"], "nominal_length_mm": r["length_mm"], "tol_mm": 0.5}).json(); agree += j["decision"] in ("PASS", "NEEDS_REVIEW")
        print(name, j["decision"], j["dw"], j["dl"])
    fine = c.post("/measure", files={"file": ("p1.png", (fx / "p1.png").read_bytes(), "image/png")}, data={"nominal_width_mm": 0, "nominal_length_mm": 0, "tol_mm": 0.05}).json()
    assert fine["decision"] == "NEEDS_REVIEW", fine                                   # 1 px > tolerance -> never auto-judged
    assert c.post("/measure", files={"file": ("x.png", (ROOT / "yolo/neu/val").glob("*/*.png").__next__().read_bytes(), "image/png")}, data={"nominal_width_mm": 1, "nominal_length_mm": 1}).status_code == 422
    assert c.post("/inspect", files={"file": ("x.txt", b"no", "text/plain")}).status_code == 400
    rid = c.get("/records").json()[0]["id"]; assert c.post(f"/records/{rid}/review", data={"action": "CONFIRMED"}).json()["review"] == "CONFIRMED"
    assert c.post(f"/records/{rid}/review", data={"action": "nope"}).status_code == 400; assert c.post("/records/99999/review", data={"action": "CONFIRMED"}).status_code == 404
    print("stats:", c.get("/stats").json()); print("signal file:", pathlib.Path(os.environ["REJECT_SIGNAL"]).read_text()); print("STATION OK")
if __name__ == "__main__": test_all()
