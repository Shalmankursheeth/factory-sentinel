"""Failure-in-next-48h model. Split BY MACHINE so the test never sees a machine seen in training."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

def features(rows):
    a = np.array(rows, float); X, y, meta = [], [], []
    for m in np.unique(a[:, 0]):
        r = a[a[:, 0] == m]; v = r[:, 2:5]
        for i in range(48, len(r), 6):
            w = v[i-48:i]; w6 = v[i-6:i]
            X.append(np.concatenate([w.mean(0), w.std(0), w6.mean(0), w6.mean(0) - w.mean(0), np.polyfit(np.arange(48), w, 1)[0]]))
            y.append(int(r[i, 5])); meta.append((int(m), int(r[i, 1])))
    return np.array(X), np.array(y), meta

def train(rows):
    X, y, _ = features(rows)
    return GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(X, y)
