"""Acoustic novelty: Mahalanobis distance to the nearest NORMAL class in embedding space."""
import numpy as np


class Mahalanobis:
    def fit(self, emb, y, shrink=0.1):
        emb = np.asarray(emb, np.float64)
        self.classes = np.unique(y)
        self.mu = np.stack([emb[y == c].mean(0) for c in self.classes])
        res = emb - self.mu[np.searchsorted(self.classes, y)]
        cov = np.cov(res.T) + 1e-6 * np.eye(emb.shape[1])
        cov = (1 - shrink) * cov + shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
        self.prec = np.linalg.inv(cov)
        self.p99 = 1.0
        return self

    def distance(self, emb):
        d = np.asarray(emb, np.float64)[:, None, :] - self.mu[None]
        return np.sqrt(np.einsum("bki,ij,bkj->bk", d, self.prec, d).min(1))

    def calibrate(self, emb_val, q=99):
        """Make a score of 0.5 equal the 99th percentile of held-out normal clips."""
        self.p99 = float(np.percentile(self.distance(emb_val), q))
        return self

    def score(self, emb):
        """Novelty in [0,1): d^5 / (d^5 + p99^5). ~0 for normal, 0.5 at the 99th percentile, ->1 beyond."""
        z = np.log(np.maximum(self.distance(emb), 1e-9)) - np.log(self.p99)
        return 1 / (1 + np.exp(-5 * np.clip(z, -20, 20)))
