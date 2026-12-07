"""Dimensional verification: camera calibration -> undistort -> sub-pixel measurement -> tolerance check.
All images are RENDERED here with a known lens distortion and known true dimensions, so measurement error is exact."""
import cv2, numpy as np, json, pathlib
rng = np.random.default_rng(0)
W, H = 1280, 960
K_TRUE = np.array([[1100., 0, 640], [0, 1100., 480], [0, 0, 1]]); D_TRUE = np.array([-0.28, 0.12, 0, 0, 0])
PX_PER_MM = 8.0   # true plane scale at the working distance

def distort(img_plane):  # render plane image then apply lens distortion via remap
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xs - K_TRUE[0, 2]) / K_TRUE[0, 0]; y = (ys - K_TRUE[1, 2]) / K_TRUE[1, 1]
    r2 = x * x + y * y; k = 1 + D_TRUE[0] * r2 + D_TRUE[1] * r2 ** 2
    mx = (x * k * K_TRUE[0, 0] + K_TRUE[0, 2]).astype(np.float32); my = (y * k * K_TRUE[1, 1] + K_TRUE[1, 2]).astype(np.float32)
    # distortion maps undistorted->distorted; we need the inverse, so sample img at the inverse by iterating
    return cv2.remap(img_plane, mx, my, cv2.INTER_LINEAR, borderValue=255)

def board(tilt):
    img = np.full((H, W), 255, np.uint8); sq = 40
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0: cv2.rectangle(img, (200 + c * sq, 150 + r * sq), (200 + (c + 1) * sq, 150 + (r + 1) * sq), 0, -1)
    M = cv2.getRotationMatrix2D((640, 480), tilt[0], tilt[1]); M[:, 2] += tilt[2:]
    return cv2.warpAffine(img, M, (W, H), borderValue=255)

def plate(width_mm, hole_mm):
    img = np.full((H, W), 235, np.uint8)
    pw, ph = int(width_mm * PX_PER_MM), int(60 * PX_PER_MM)
    x0, y0 = 640 - pw // 2, 480 - ph // 2
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), 60, -1, cv2.LINE_AA)
    cv2.circle(img, (640, 480), int(hole_mm * PX_PER_MM / 2), 235, -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0).astype(float) + rng.normal(0, 3.0, img.shape)   # sensor noise, sigma 3 grey levels
    return np.clip(img, 0, 255).astype(np.uint8)

def measure(img, px_per_mm):
    _, bw = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY_INV)
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max([c for c, h in zip(cnts, hier[0]) if h[3] == -1], key=cv2.contourArea)
    hole = max([c for c, h in zip(cnts, hier[0]) if h[3] != -1], key=cv2.contourArea)
    def edges(row):                                                       # sub-pixel crossings of the 50% level (linear interpolation)
        lvl = (60 + 235) / 2; idx = np.where(np.diff((row > lvl).astype(int)) != 0)[0]
        xs = [i + (lvl - row[i]) / (row[i + 1] - row[i]) for i in idx]
        return (xs[0], xs[-1]) if len(xs) >= 2 else None
    ys = range(280, 360)                                                  # rows clear of the hole
    sm = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.2)
    ws = [e[1] - e[0] for e in (edges(sm[y]) for y in ys) if e]
    w = float(np.mean(ws)); h = 0
    x, y, bw_, bh_ = cv2.boundingRect(hole); pad = 6                      # sub-pixel hole: grey-level area inside a padded ROI
    roi = img[y - pad:y + bh_ + pad, x - pad:x + bw_ + pad].astype(float)
    frac = np.clip((roi - 60) / (235 - 60), 0, 1)                         # 0 = part, 1 = background seen through hole
    d_hole = 2 * np.sqrt(frac.sum() / np.pi)
    return max(w, h) / px_per_mm, d_hole / px_per_mm

if __name__ == "__main__":
    # 1. calibrate from 12 views of a chessboard (9x6 inner corners)
    objp = np.zeros((54, 3), np.float32); objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 40
    op, ip = [], []
    for i in range(12):
        im = distort(board((rng.uniform(-25, 25), rng.uniform(.85, 1.1), rng.uniform(-60, 60), rng.uniform(-60, 60))))
        ok, c = cv2.findChessboardCorners(im, (9, 6))
        if ok: ip.append(cv2.cornerSubPix(im, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4))); op.append(objp)
    rms, K, D, *_ = cv2.calibrateCamera(op, ip, (W, H), None, None)
    print(f"calibration: {len(op)}/12 views used, reprojection RMS {rms:.3f} px, k1 est {D[0,0]:.3f}")
    # 2. master-part offset: one part of known size removes any constant edge bias (standard gauge practice)
    def run(tw, th):
        dist = distort(plate(tw, th)); m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
        return measure(dist, PX_PER_MM), measure(cv2.remap(dist, m1, m2, cv2.INTER_LINEAR, borderValue=235), PX_PER_MM)
    drawn = lambda tw, th: (int(tw * PX_PER_MM) / PX_PER_MM, 2 * int(th * PX_PER_MM / 2) / PX_PER_MM)   # sizes actually rendered
    _, (mw, mh) = run(100.0, 20.0); dw, dh = drawn(100.0, 20.0)
    off_w, off_h = mw - dw, mh - dh
    print(f"master-part offset: width {off_w:+.3f} mm, hole {off_h:+.3f} mm")
    results = []
    for tw, th in [(100.0, 20.0), (100.25, 20.0), (100.0, 20.25), (99.875, 19.75), (100.0, 19.75), (100.5, 20.5)]:
        (rw, _), (uw, uh) = run(tw, th); uw -= off_w; uh -= off_h; dw, dh = drawn(tw, th)
        truth_ok = abs(dw - 100) <= .1 + 1e-9 and abs(dh - 20) <= .1 + 1e-9; meas_ok = abs(uw - 100) <= .1 and abs(uh - 20) <= .1
        results.append(dict(true_w=dw, true_hole=dh, uncalibrated_w_err=round(rw - dw, 3), w_err=round(uw - dw, 3), hole_err=round(float(uh - dh), 3),
                            truth="PASS" if truth_ok else "FAIL", measured="PASS" if meas_ok else "FAIL", agree=bool(truth_ok == meas_ok)))
        print(results[-1])
    print("verdicts agree with truth:", sum(r["agree"] for r in results), "/", len(results))
    pathlib.Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))
