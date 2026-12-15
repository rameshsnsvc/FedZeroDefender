import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .local import predict


def vector(m):
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy()


def put(m, v):
    torch.nn.utils.vector_to_parameters(
        torch.tensor(v, dtype=torch.float32, device=next(m.parameters()).device),
        m.parameters(),
    )


def anomaly(v):
    a = np.linalg.norm(v - v.mean(0), axis=1)
    med = np.median(a)
    return a, -np.expm1(-a / max(2 * med, 1e-12))


def combine(v, w, mode, f=1):
    if mode == "trim":
        r = int(0.2 * len(v))
        return np.sort(v, axis=0)[r : len(v) - r].mean(0)
    if mode == "krum":
        if len(v) < 2 * f + 3:
            raise ValueError("Krum requires K >= 2f+3")
        from scipy.spatial.distance import cdist

        scores = np.sort(cdist(v, v, "sqeuclidean"), axis=1)[:, 1 : len(v) - f - 1].sum(
            1
        )
        return v[scores.argmin()]
    return w @ v


class Trust:
    def __init__(self, k):
        self.ts = np.full(k, 0.5)
        self.low = np.zeros(k, int)

    def decide(self, v, indices, d, m, dev, c):
        dist, a = anomaly(v)
        med = np.median(dist)
        good = (
            dist <= med + 2.5 * 1.4826 * np.median(abs(dist - med))
            if c.get("mad")
            else a <= c.get("threshold", 0.6)
        )
        if not c.get("filter", True):
            good[:] = True
        quality = []
        for i, x in zip(indices, v):
            put(m, x)
            p = predict(m, d, d.audit, dev)
            y = d.y[d.audit]
            quality.append(0.4 * roc_auc_score(y, p) + 0.3 * np.mean(p[y == 0] <= 0.5))
        self.ts[indices] = 0.8 * self.ts[indices] + 0.2 * (quality + 0.3 * (1 - a))
        self.low[indices] = np.where(self.ts[indices] < 0.5, self.low[indices] + 1, 0)
        if c.get("quarantine", True):
            good &= self.low[indices] < 3
        w = np.array([len(d.ids[i]) for i in indices], float) * good
        if c.get("trust", True):
            w *= self.ts[indices] * (1 - a)
        return w / w.sum() if w.sum() > 0 else np.zeros_like(w), a
