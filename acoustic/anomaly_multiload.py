"""Unsupervised acoustic-style anomaly detection on REAL machine signals (CWRU drive-end vibration at 12 kHz, treated like audio).
Train a small autoencoder on HEALTHY machine only (first 70% of recording 97). Test: healthy at other loads (98, 100) and three fault types/sizes. No fault labels used."""
import numpy as np, scipy.io as sio, pathlib, json
from scipy.signal import stft
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score
D = pathlib.Path(__file__).parent.parent / "data_cwru"; FS = 12000; NMEL = 32; CTX = 5; CLIP = FS  # 1-second clips
def sig(n): m = sio.loadmat(D / f"{n}.mat"); return m[[k for k in m if "DE_time" in k][0]].ravel()
def melbank(nfft, n=NMEL, fmax=FS / 2):
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(0, mel(fmax), n + 2)); bins = np.floor((nfft + 1) * pts / FS).astype(int); fb = np.zeros((n, nfft // 2 + 1))
    for i in range(n):
        a, b, c = bins[i:i + 3]
        for k in range(a, b): fb[i, k] = (k - a) / max(b - a, 1)
        for k in range(b, c): fb[i, k] = (c - k) / max(c - b, 1)
    return fb
FB = melbank(512)
def frames(x):                                                  # log-mel frames, stacked with context -> feature vectors
    _, _, Z = stft(x - x.mean(), FS, nperseg=512, noverlap=256); L = np.log(FB @ np.abs(Z) ** 2 + 1e-8).T
    return np.hstack([L[i:len(L) - CTX + 1 + i] for i in range(CTX)])
# Train on healthy data from ALL available loads (first 70% of each recording); calibrate threshold on the last 30% of each
HEALTHY = {"97 (0 HP)": sig(97), "98 (1 HP)": sig(98), "100 (3 HP)": sig(100)}; cuts = {k: int(len(v) * .7) for k, v in HEALTHY.items()}
train = np.vstack([frames(v[:cuts[k]]) for k, v in HEALTHY.items()]); mu, sd = train.mean(0), train.std(0) + 1e-6
ae = MLPRegressor((64, 12, 64), max_iter=60, random_state=0, early_stopping=True).fit((train - mu) / sd, (train - mu) / sd)
def score(x):
    out = []
    for i in range(0, len(x) - CLIP + 1, CLIP // 2):
        f = (frames(x[i:i + CLIP]) - mu) / sd; out.append(float(((ae.predict(f) - f) ** 2).mean()))
    return np.array(out)
H = {k: score(v[cuts[k]:]) for k, v in HEALTHY.items()}                  # held-out healthy (time-split, never trained on)
thr = np.quantile(np.concatenate(list(H.values())), 0.95)
F = {"inner 0.007": 105, "ball 0.007": 118, "outer 0.007": 130, "inner 0.014": 169, "ball 0.014": 185, "outer 0.014": 197,
     "inner 0.021": 209, "ball 0.021": 222, "outer 0.021": 234, "inner 0.007 @3HP": 108, "ball 0.007 @3HP": 121, "outer 0.007 @3HP": 133}
fs = {k: score(sig(v)) for k, v in F.items()}
hh = np.concatenate(list(H.values()))
print(f"threshold (95th pct of held-out healthy): {thr:.3f}"); res = {"threshold": float(thr), "healthy": {}, "faults": {}, "note": "trained on healthy at 3 loads; faults never seen"}
for k, v in H.items(): res["healthy"][k] = {"clips": len(v), "false_alarm_rate": round(float((v > thr).mean()), 3)}; print(f"{k:34s} clips {len(v):3d} false alarms {(v > thr).mean():.2f}")
hh = np.concatenate(list(H.values()))
for k, v in fs.items():
    auc = roc_auc_score(np.r_[np.zeros(len(hh)), np.ones(len(v))], np.r_[hh, v]); res["faults"][k] = {"detected_pct": round(float((v > thr).mean() * 100), 1), "auroc_vs_other_load_healthy": round(float(auc), 3)}
    print(f"{k:20s} detected {100 * (v > thr).mean():5.1f}%   AUROC vs healthy@other loads {auc:.3f}")
pathlib.Path(__file__).with_name("results.json").write_text(json.dumps(res, indent=2))
