"""Shift-aware inspector: abstain (send to a human) when the image looks unlike the training data OR the conformal prediction set is not a single class.
Fit on train features; calibrate thresholds on half of the held-out images; test on the other half under 14 corruptions. Usage: shift_aware.py <weights> <out.json>"""
import sys, json, pathlib, numpy as np, cv2, torch
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
H = pathlib.Path(__file__).parent; rng = np.random.default_rng(0); ALPHA = 0.02
m = YOLO(sys.argv[1]); names = [m.names[i] for i in range(len(m.names))]; feats = []
m.model.model[-1].linear.register_forward_hook(lambda mod, inp, out: feats.append(inp[0].detach().cpu().numpy()))
def run(imgs):
    feats.clear(); rs = m.predict([np.ascontiguousarray(i) for i in imgs], imgsz=200, device="cpu", verbose=False)
    return np.vstack([r.probs.data.cpu().numpy()[None] for r in rs]), np.vstack(feats)
def load(split): 
    ps = sorted((H / ("neu_aug" if split == "train_aug" else "neu") / ("train" if split == "train_aug" else split)).glob("*/*.png")); return [np.asarray(Image.open(p).convert("RGB")) for p in ps], np.array([names.index(p.parent.name) for p in ps])
Xtr, ytr = load("train_aug" if "neu_aug" in sys.argv[1] else "train"); Xv, yv = load("val")
_, Ftr = run(Xtr); pca = PCA(48, random_state=0).fit(Ftr); Z = pca.transform(Ftr)
mu = np.array([Z[ytr == c].mean(0) for c in range(len(names))]); lw = LedoitWolf().fit(Z - mu[ytr]); P = lw.precision_
def shift(F):                                                    # min-over-classes Mahalanobis distance
    Zf = pca.transform(F); d = [np.einsum("ij,jk,ik->i", Zf - mu[c], P, Zf - mu[c]) for c in range(len(names))]; return np.min(d, 0)
ic, it = train_test_split(np.arange(len(yv)), test_size=0.5, stratify=yv, random_state=0)
pc, fc = run([Xv[i] for i in ic]); yc = yv[ic]
q = np.quantile(1 - pc[np.arange(len(yc)), yc], min(1, (1 - ALPHA) * (1 + 1 / len(yc))))   # conformal threshold: set = {k : 1-p_k <= q}
sh_thr = np.quantile(shift(fc), 0.99); conf_thr = np.quantile(pc.max(1), 0.05)
print(f"calibration: {len(ic)} imgs; conformal q={q:.3f}; shift thr={sh_thr:.1f}; conf thr={conf_thr:.3f}")
def stats(i):                                                    # raw-image noise (Immerkaer) and sharpness (mean Sobel magnitude)
    g = cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float32)
    noise = np.sqrt(np.pi / 2) / (6 * (g.shape[0] - 2) * (g.shape[1] - 2)) * np.abs(cv2.filter2D(g, -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32))[1:-1, 1:-1]).sum()
    sharp = np.sqrt(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2).mean()
    return noise, sharp
cs = np.array([stats(Xv[i]) for i in ic]); noise_thr = np.quantile(cs[:, 0], 0.99) * 1.1; sharp_thr = np.quantile(cs[:, 1], 0.01) * 0.9
print(f"input gate: noise <= {noise_thr:.2f}, sharpness >= {sharp_thr:.2f}  (clean calibration range noise {cs[:,0].min():.2f}-{cs[:,0].max():.2f})")
def rot(i, a): M = cv2.getRotationMatrix2D((100, 100), a, 1); return cv2.warpAffine(i, M, (200, 200), borderMode=cv2.BORDER_REFLECT)
def jpeg(i, q): ok, enc = cv2.imencode(".jpg", i[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(enc, 1)[..., ::-1]
def motion(i, k): K = np.zeros((k, k), np.float32); K[k // 2, :] = 1 / k; return cv2.filter2D(i, -1, K)
def sp(i, p):
    o = i.copy(); r = rng.random(i.shape[:2]); o[r < p / 2] = 0; o[r > 1 - p / 2] = 255; return o
def vig(i):
    y, x = np.mgrid[0:200, 0:200]; d = np.sqrt((x - 100) ** 2 + (y - 100) ** 2) / 141; return np.clip(i * (1 - 0.8 * d ** 2)[..., None], 0, 255).astype(np.uint8)
def gamma(i, g): return (255 * (i / 255.0) ** g).astype(np.uint8)
def lowres(i, f): return cv2.resize(cv2.resize(i, (int(200 * f), int(200 * f)), interpolation=cv2.INTER_AREA), (200, 200), interpolation=cv2.INTER_LINEAR)
T = {"clean": lambda i: i, "jpeg q20": lambda i: jpeg(i, 20), "jpeg q8": lambda i: jpeg(i, 8), "motion blur 9": lambda i: motion(i, 9), "motion blur 17": lambda i: motion(i, 17),
     "salt-pepper 2%": lambda i: sp(i, .02), "salt-pepper 8%": lambda i: sp(i, .08), "vignette": vig, "gamma 0.5": lambda i: gamma(i, .5), "gamma 2.0": lambda i: gamma(i, 2.0),
     "low-res x0.4": lambda i: lowres(i, .4)}
out = {}
for k, f in T.items():
    imgs_t = [f(Xv[i]) for i in it]; st = np.array([stats(i) for i in imgs_t]); input_ok = (st[:, 0] <= noise_thr) & (st[:, 1] >= sharp_thr)
    p, F = run(imgs_t); y = yv[it]; pred = p.argmax(1); ok = pred == y
    single = ((1 - p) <= q).sum(1) == 1; trusted = shift(F) <= sh_thr
    pol = {"always_predict": np.ones(len(y), bool), "confidence_only": p.max(1) >= conf_thr, "conformal": single, "conformal+shift_gate": single & trusted, "conformal+shift+input_gate": single & trusted & input_ok}
    out[k] = {n: {"coverage": round(float(a.mean()), 3), "acc_on_accepted": round(float(ok[a].mean()), 3) if a.any() else None,
                  "wrong_accepted_pct_of_all": round(float((a & ~ok).mean() * 100), 1)} for n, a in pol.items()}
    r = out[k]; print(f"{k:16s} predict-all acc {r['always_predict']['acc_on_accepted']:.2f} | conformal cov {r['conformal']['coverage']:.2f} acc {r['conformal']['acc_on_accepted']} | +shift cov {r['conformal+shift_gate']['coverage']:.2f} acc {r['conformal+shift_gate']['acc_on_accepted']} wrong-accepted {r['conformal+shift_gate']['wrong_accepted_pct_of_all']}% | +INPUT gate cov {r['conformal+shift+input_gate']['coverage']:.2f} acc {r['conformal+shift+input_gate']['acc_on_accepted']} wrong-accepted {r['conformal+shift+input_gate']['wrong_accepted_pct_of_all']}%")
json.dump(out, open(sys.argv[2], "w"), indent=2)
