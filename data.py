"""Synthetic data. ALL DATA HERE IS SIMULATED - label it as such in every demo."""
import numpy as np
from scipy.ndimage import gaussian_filter

S = 64

def part(rng, defect=None):
    """A brushed-metal part image in [0,1]; returns (image, mask)."""
    yy, xx = np.mgrid[0:S, 0:S]
    base = 0.55 + 0.1 * np.sin(xx / 3.0 + rng.uniform(0, 6))          # brushing lines
    base += gaussian_filter(rng.normal(0, 1, (S, S)), 1.2) * 0.12     # surface grain
    base += (xx / S - 0.5) * rng.uniform(-0.1, 0.1)                   # lighting drift
    img = base + rng.normal(0, 0.015, (S, S))
    mask = np.zeros((S, S), bool)
    if defect == "scratch":
        x0, y0 = rng.integers(8, 56, 2); a = rng.uniform(0, np.pi); L = rng.integers(14, 30)
        for t in np.linspace(0, L, L * 3):
            x, y = int(x0 + t * np.cos(a)), int(y0 + t * np.sin(a))
            if 0 <= x < S and 0 <= y < S: mask[y, x] = True
        img[mask] -= rng.uniform(0.18, 0.3)
    elif defect == "dent":
        cx, cy = rng.integers(12, 52, 2); r = rng.integers(3, 6)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        img[mask] -= rng.uniform(0.15, 0.28)
    elif defect == "crack":
        x, y = int(rng.integers(10, 54)), int(rng.integers(6, 20))
        for _ in range(rng.integers(18, 34)):
            mask[y, x] = True
            y = min(S - 1, y + 1); x = int(np.clip(x + rng.integers(-1, 2), 0, S - 1))
        img[mask] -= rng.uniform(0.2, 0.32)
    return np.clip(img, 0, 1), mask

KINDS = ["scratch", "dent", "crack"]

def parts(n_good, n_bad, seed):
    rng = np.random.default_rng(seed)
    imgs, masks, labels, kinds = [], [], [], []
    for _ in range(n_good):
        i, m = part(rng); imgs.append(i); masks.append(m); labels.append(0); kinds.append("good")
    for k in range(n_bad):
        d = KINDS[k % 3]; i, m = part(rng, d); imgs.append(i); masks.append(m); labels.append(1); kinds.append(d)
    return np.array(imgs), np.array(masks), np.array(labels), kinds

def machines(n_machines, seed, hours=900):
    """Hourly vibration/temp/current. Some machines degrade then fail; wear is gradual and noisy."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_machines):
        fails = rng.random() < 0.6
        t_fail = int(rng.integers(300, hours - 20)) if fails else None
        load = rng.uniform(0.8, 1.2)
        for h in range(hours):
            wear = 0.0
            if fails:
                lead = t_fail - h
                wear = float(np.clip(1 - lead / 120, 0, 1)) ** 1.5 if lead >= 0 else 0
                if lead < 0: break
            shift = 1 + 0.15 * np.sin(2 * np.pi * h / 24)
            vib = 2.0 * load * shift + 2.2 * wear + rng.normal(0, 0.35)
            tmp = 60 + 6 * load * shift + 9 * wear + rng.normal(0, 1.5)
            cur = 12 * load * shift + 2.5 * wear + rng.normal(0, 0.6)
            rows.append((m, h, vib, tmp, cur, 1 if fails and 0 <= t_fail - h <= 48 else 0, t_fail if fails else -1))
    return rows
