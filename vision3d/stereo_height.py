"""Stereo depth -> height of a raised feature. Stereo pairs are RENDERED (known geometry), so height error is exact.
Setup: rectified cameras, focal f=1200 px, baseline B=60 mm, table plane at Z0=400 mm. depth Z = f*B/disparity."""
import cv2, numpy as np, json, pathlib
F, B, Z0 = 1200.0, 60.0, 400.0; W, H = 640, 480; rng = np.random.default_rng(0)
tex = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 1.2); tex = (255 * (tex - tex.min()) / (tex.max() - tex.min())).astype(np.uint8)  # random speckle texture
def pair(h_mm, noise=2.0):
    disp = np.full((H, W), F * B / Z0, np.float32)                       # table plane
    disp[190:290, 250:390] = F * B / (Z0 - h_mm)                         # raised block, height h_mm, 140x100 px region
    xs = np.arange(W, dtype=np.float32)[None].repeat(H, 0); ys = np.arange(H, dtype=np.float32)[None].T.repeat(W, 1)
    left = tex.astype(np.float32); right = cv2.remap(left, xs + disp, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # right(x) = left(x + d)
    l = np.clip(left + rng.normal(0, noise, left.shape), 0, 255).astype(np.uint8); r = np.clip(right + rng.normal(0, noise, right.shape), 0, 255).astype(np.uint8)
    return l, r
sgbm = cv2.StereoSGBM_create(minDisparity=150, numDisparities=64, blockSize=9, P1=8 * 81, P2=32 * 81, uniquenessRatio=8, speckleWindowSize=80, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
def height(l, r):
    d = sgbm.compute(l, r).astype(np.float32) / 16.0                     # standard order: disparity = x_left - x_right
    plane = d[60:140, 60:400]; block = d[215:265, 490:560]      # block seen in the LEFT frame sits ~200 px right of where it was drawn (disparity shift)
    pv, bv = plane[plane > 150], block[block > 150]
    if len(pv) < 100 or len(bv) < 100: return None
    zp, zb = F * B / np.median(pv), F * B / np.median(bv); return zp - zb  # mm above the table
res = []
for h in (2, 5, 10, 20, 40):
    es = []
    for k in range(5):
        l, r = pair(h); est = height(l, r)
        if est is not None: es.append(est - h)
    res.append(dict(true_mm=h, n_ok=len(es), mean_err_mm=round(float(np.mean(es)), 2) if es else None, std_mm=round(float(np.std(es)), 2) if es else None))
    print(res[-1])
print(f"depth resolution at the table: 1 px disparity = {Z0**2 / (F * B):.2f} mm of height")
pathlib.Path(__file__).with_name("results.json").write_text(json.dumps(res, indent=2))
