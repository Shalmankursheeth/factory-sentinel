"""STAND-IN photos (generated, NOT real) to test the tool. Each has a scale chessboard (7x5 inner corners, 10 mm squares) and a part."""
import cv2, numpy as np, pathlib, csv
rng = np.random.default_rng(5); D = pathlib.Path(__file__).parent / "fixture"; D.mkdir(exist_ok=True); rows = []
for n in range(8):
    ppm = rng.uniform(3.6, 4.6); sq = int(10 * ppm); img = np.full((720, 1000, 3), 225, np.uint8)
    x0, y0 = 40, 40
    for r in range(6):
        for c in range(8):
            if (r + c) % 2 == 0: cv2.rectangle(img, (x0 + c * sq, y0 + r * sq), (x0 + (c + 1) * sq, y0 + (r + 1) * sq), (20, 20, 20), -1)
    ppm = sq / 10                                                        # true scale as drawn
    w, l, h = rng.uniform(25, 45), rng.uniform(60, 85), rng.choice([0, 8, 10, 12])
    cx, cy = 640, 400; cv2.rectangle(img, (int(cx - l * ppm / 2), int(cy - w * ppm / 2)), (int(cx + l * ppm / 2), int(cy + w * ppm / 2)), (90, 90, 90), -1, cv2.LINE_AA)
    if h: cv2.circle(img, (cx, cy), int(h * ppm / 2), (225, 225, 225), -1, cv2.LINE_AA)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8); cv2.imwrite(str(D / f"p{n}.png"), img)
    rows.append(dict(file=f"p{n}.png", width_mm=round(int(w * ppm) / ppm, 2), length_mm=round(int(l * ppm) / ppm, 2), hole_mm=round(2 * int(h * ppm / 2) / ppm, 2) if h else ""))
with open(D / "truth.csv", "w", newline="") as f: w_ = csv.DictWriter(f, rows[0].keys()); w_.writeheader(); w_.writerows(rows)
