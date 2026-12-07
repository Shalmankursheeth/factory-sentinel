"""Real data: Case Western Reserve University bearing set (12 kHz drive-end, 0 HP load). Public benchmark."""
import numpy as np, scipy.io as sio, pathlib, json
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
D = pathlib.Path(__file__).parent / "data_cwru"
FILES = {97: "healthy", 105: "inner_race", 118: "ball", 130: "outer_race"}
W = 2048
def feats(w):
    sp = np.abs(np.fft.rfft(w * np.hanning(W))); b = np.array_split(sp[1:], 16)
    return np.concatenate([[w.std(), kurtosis(w), np.abs(w).max() / w.std(), np.abs(w).mean()], [x.sum() for x in b]])
Xtr, ytr, Xte, yte = [], [], [], []
for f, name in FILES.items():
    m = sio.loadmat(D / f"{f}.mat"); x = m[[k for k in m if "DE_time" in k][0]].ravel()
    cut = int(len(x) * 0.7)
    for seg, X, y, lo, hi in ((x[:cut], Xtr, ytr, 0, cut), (x[cut:], Xte, yte, 0, len(x) - cut)):
        for i in range(0, len(seg) - W, W // 2): X.append(feats(seg[i:i+W])); y.append(name)
clf = GradientBoostingClassifier(n_estimators=100, random_state=0).fit(Xtr, ytr)
p = clf.predict(Xte)
print(classification_report(yte, p, digits=3)); print(confusion_matrix(yte, p, labels=list(FILES.values())))
