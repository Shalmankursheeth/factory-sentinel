"""Measure real parts from phone photos and compare with caliper readings.
Each photo must contain the printed scale chessboard (same plane as the part, camera roughly overhead). It sets mm/pixel per photo.
Usage: python measure_photos.py photos_dir truth.csv [--cols 7 --rows 5 --square-mm 10]
truth.csv columns: file,width_mm,length_mm,hole_mm   (hole_mm may be blank)"""
import argparse, csv, pathlib, sys, cv2, numpy as np

def scale(gray, pattern, square_mm):
    ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None, None
    c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)).reshape(pattern[1], pattern[0], 2)
    d = np.concatenate([np.linalg.norm(np.diff(c, axis=1), axis=2).ravel(), np.linalg.norm(np.diff(c, axis=0), axis=2).ravel()])
    return float(np.median(d) / square_mm), c.reshape(-1, 2)           # px per mm

def measure(path, pattern, square_mm):
    img = cv2.imread(str(path)); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ppm, corners = scale(gray, pattern, square_mm)
    if ppm is None: return None
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    mask = np.zeros_like(gray); hull = cv2.convexHull(corners.astype(np.int32))
    pad = int(square_mm * ppm * 1.2); cv2.fillConvexPoly(mask, hull, 255); mask = cv2.dilate(mask, np.ones((2 * pad + 1,) * 2, np.uint8))
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw[gray.shape[0] // 20, gray.shape[1] // 20] == 255: bw = 255 - bw      # background should be 0 (corner pixel is background)
    bw[mask > 0] = 0
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outers = [i for i, h in enumerate(hier[0]) if h[3] == -1 and cv2.contourArea(cnts[i]) > 400]
    if not outers: return None
    o = max(outers, key=lambda i: cv2.contourArea(cnts[i]))
    (_, _), (w, l), _ = cv2.minAreaRect(cnts[o]); w, l = sorted((w / ppm, l / ppm))
    holes = [cv2.contourArea(cnts[i]) for i, h in enumerate(hier[0]) if h[3] == o and cv2.contourArea(cnts[i]) > 50]
    hole = 2 * np.sqrt(max(holes) / np.pi) / ppm if holes else None     # area-equivalent diameter
    return dict(width_mm=w, length_mm=l, hole_mm=hole, px_per_mm=ppm)

def main():
    a = argparse.ArgumentParser(); a.add_argument("photos"); a.add_argument("truth")
    a.add_argument("--cols", type=int, default=7); a.add_argument("--rows", type=int, default=5); a.add_argument("--square-mm", type=float, default=10.0)
    a.add_argument("--master", help="file name of a master/gauge part in truth.csv: its constant bias is subtracted from every other part and it is left out of the stats")
    a = a.parse_args(); rows = list(csv.DictReader(open(a.truth))); errs = {"width_mm": [], "length_mm": [], "hole_mm": []}; out = []
    off = {k: 0.0 for k in errs}
    if a.master:
        mr = next(r for r in rows if r["file"] == a.master); mm = measure(pathlib.Path(a.photos) / a.master, (a.cols, a.rows), a.square_mm)
        for k in errs:
            if mr.get(k) not in (None, "") and mm and mm[k] is not None: off[k] = mm[k] - float(mr[k])
        print("master offsets (mm):", {k: round(v, 3) for k, v in off.items()}); rows = [r for r in rows if r["file"] != a.master]
    for r in rows:
        m = measure(pathlib.Path(a.photos) / r["file"], (a.cols, a.rows), a.square_mm)
        if m is None: print(f"{r['file']}: SKIPPED (scale board or part not found)"); continue
        line = {"file": r["file"]}
        for k in errs:
            if r.get(k) not in (None, "") and m[k] is not None:
                e = m[k] - off[k] - float(r[k]); errs[k].append(e); line[k + "_err"] = round(e, 3)
        out.append(line); print(line)
    print(f"\nmeasured {len(out)}/{len(rows)} photos")
    for k, e in errs.items():
        if e: e = np.array(e); print(f"{k:10s} n={len(e)} bias {e.mean():+.3f} mm  mean|err| {np.abs(e).mean():.3f}  max|err| {np.abs(e).max():.3f}  std {e.std():.3f}")

if __name__ == "__main__": main()
