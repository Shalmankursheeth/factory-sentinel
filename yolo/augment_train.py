"""Build neu_aug: train = originals + 2 random degraded copies each; val = identical untouched copy of neu/val."""
import pathlib, shutil, numpy as np, cv2
from PIL import Image
H = pathlib.Path(__file__).parent; rng = np.random.default_rng(1)
def degrade(i):
    i = i.astype(np.float32)
    if rng.random() < .6: i = cv2.GaussianBlur(i, (0, 0), rng.uniform(.5, 2.5))
    if rng.random() < .8: i = i + rng.normal(0, rng.uniform(5, 40), i.shape)
    if rng.random() < .6: i = i * rng.uniform(.5, 1.6)
    return np.clip(i, 0, 255).astype(np.uint8)
out = H / "neu_aug"; shutil.rmtree(out, ignore_errors=True); shutil.copytree(H / "neu" / "val", out / "val")
n = 0
for p in (H / "neu" / "train").glob("*/*.png"):
    d = out / "train" / p.parent.name; d.mkdir(parents=True, exist_ok=True); shutil.copy(p, d / p.name)
    im = np.asarray(Image.open(p).convert("RGB"))
    for k in range(2): Image.fromarray(degrade(im)).save(d / f"{p.stem}_a{k}.png"); n += 1
print("augmented copies:", n)
