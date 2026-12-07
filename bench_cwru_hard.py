"""Harder CWRU test: train and test on DIFFERENT fault sizes / loads. Public benchmark, real data."""
import numpy as np, scipy.io as sio, pathlib
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
D = pathlib.Path(__file__).parent / "data_cwru"; W = 2048
L = ["healthy", "inner_race", "ball", "outer_race"]
def feats(w):
    w = w - w.mean(); sp = np.abs(np.fft.rfft(w * np.hanning(W))); b = np.array_split(sp[1:], 16)
    n = sum(x.sum() for x in b) + 1e-9
    return np.concatenate([[kurtosis(w), np.abs(w).max() / w.std()], [x.sum() / n for x in b]])  # scale-free
def load(files):
    X, y = [], []
    for f, lab in files.items():
        m = sio.loadmat(D / f"{f}.mat"); x = m[[k for k in m if "DE_time" in k][0]].ravel()
        for i in range(0, len(x) - W, W // 2): X.append(feats(x[i:i+W])); y.append(lab)
    return np.array(X), np.array(y)
def run(name, tr, te):
    Xa, ya = load(tr); Xb, yb = load(te)
    p = GradientBoostingClassifier(n_estimators=100, random_state=0).fit(Xa, ya).predict(Xb)
    print(f"\n{name}: accuracy {accuracy_score(yb, p):.3f}"); print(L); print(confusion_matrix(yb, p, labels=L))
run("UNSEEN FAULT SIZE (train 0.007+0.014, test 0.021)",
    {97:"healthy",105:"inner_race",118:"ball",130:"outer_race",169:"inner_race",185:"ball",197:"outer_race"},
    {98:"healthy",209:"inner_race",222:"ball",234:"outer_race"})
run("UNSEEN LOAD (train 0 HP, test 3 HP)",
    {97:"healthy",105:"inner_race",118:"ball",130:"outer_race"},
    {100:"healthy",108:"inner_race",121:"ball",133:"outer_race"})
