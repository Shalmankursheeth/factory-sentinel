"""Anomaly detection trained on GOOD parts only (no defect labels needed - realistic for a new line)."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter
P, STEP = 8, 4

def _patches(img):
    out, pos = [], []
    for y in range(0, img.shape[0] - P + 1, STEP):
        for x in range(0, img.shape[1] - P + 1, STEP):
            p = img[y:y+P, x:x+P]; p = p - p.mean()      # ignore brightness drift
            gy, gx = np.gradient(p)
            out.append(np.concatenate([p.ravel(), [p.std() * 10, np.abs(gx).mean() * 10, np.abs(gy).mean() * 10]]))
            pos.append((y, x))
    return np.array(out), pos

class DefectDetector:
    def fit(self, good_imgs):
        cut = int(len(good_imgs) * 0.75)            # hold out good parts to calibrate the alarm threshold
        X = np.concatenate([_patches(i)[0] for i in good_imgs[:cut]])
        self.nn = NearestNeighbors(n_neighbors=1).fit(X)
        scores = [self.score(i)[0] for i in good_imgs[cut:]]
        self.thr = float(np.percentile(scores, 99) * 1.1)   # alarm threshold from good parts only
        return self

    def score(self, img):
        f, pos = _patches(img)
        d = self.nn.kneighbors(f)[0][:, 0]
        heat = np.zeros(img.shape); cnt = np.zeros(img.shape)
        for (y, x), v in zip(pos, d):
            heat[y:y+P, x:x+P] += v; cnt[y:y+P, x:x+P] += 1
        heat = gaussian_filter(heat / np.maximum(cnt, 1), 1.0)
        return float(heat.max()), heat
