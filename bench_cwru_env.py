"""Fault type via envelope spectrum at bearing fault frequencies (SKF 6205 geometry, CWRU drive end)."""
import numpy as np, scipy.io as sio, pathlib
from scipy.signal import butter, sosfiltfilt, hilbert
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
D = pathlib.Path(__file__).parent / "data_cwru"; FS = 12000; W = 8192
L = ["healthy", "inner_race", "ball", "outer_race"]
RPM = {0: 1797, 1: 1772, 3: 1730}; ORD = {"inner_race": 5.415, "outer_race": 3.585, "ball": 2.357}  # x shaft freq
SOS = butter(4, [2000, 5000], "bandpass", fs=FS, output="sos")
def feats(w, rpm):
    e = np.abs(hilbert(sosfiltfilt(SOS, w - w.mean()))); e -= e.mean()
    sp = np.abs(np.fft.rfft(e * np.hanning(len(e)))); fr = np.fft.rfftfreq(len(e), 1 / FS); tot = sp[(fr > 10) & (fr < 600)].sum() + 1e-9
    f = []
    for name in ("inner_race", "outer_race", "ball"):
        for h in (1, 2, 3):
            c = ORD[name] * rpm / 60 * h; band = (fr > c * .96) & (fr < c * 1.04); f.append(sp[band].max() / tot)
    f += [sp[(fr > rpm / 60 * .96) & (fr < rpm / 60 * 1.04)].max() / tot]
    return np.array(f)
def load(files):
    X, y = [], []
    for fn, (lab, load_hp) in files.items():
        m = sio.loadmat(D / f"{fn}.mat"); x = m[[k for k in m if "DE_time" in k][0]].ravel()
        for i in range(0, len(x) - W, W // 2): X.append(feats(x[i:i+W], RPM[load_hp])); y.append(lab)
    return np.array(X), np.array(y)
def run(name, tr, te):
    Xa, ya = load(tr); Xb, yb = load(te)
    p = GradientBoostingClassifier(n_estimators=100, random_state=0).fit(Xa, ya).predict(Xb)
    print(f"\n{name}: accuracy {accuracy_score(yb, p):.3f}"); print(L); print(confusion_matrix(yb, p, labels=L))
H, I, B, O = "healthy", "inner_race", "ball", "outer_race"
run("UNSEEN FAULT SIZE (train 0.007+0.014, test 0.021)",
    {97:(H,0),105:(I,0),118:(B,0),130:(O,0),169:(I,0),185:(B,0),197:(O,0)}, {98:(H,1),209:(I,0),222:(B,0),234:(O,0)})
run("UNSEEN LOAD (train 0 HP, test 3 HP)", {97:(H,0),105:(I,0),118:(B,0),130:(O,0)}, {100:(H,3),108:(I,3),121:(B,3),133:(O,3)})
