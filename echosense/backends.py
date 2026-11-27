"""Two interchangeable models behind one interface:  predict(X) -> (activity_probs, occupancy_probs, embedding)
and novelty(embedding) -> score in [0, 1).   TorchBackend = CNN + LSTM;  LiteBackend = scikit-learn baseline."""
import pickle
import numpy as np
from . import config as C
from .ood import Mahalanobis

_M = np.zeros((len(C.ACTIVITIES), 4)); _M[np.arange(len(C.ACTIVITIES)), C.ACT_TO_OCC] = 1


def occ_from_act(pa):
    """Occupancy distribution implied by activity probabilities."""
    return np.asarray(pa) @ _M


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------- scikit-learn baseline
def _feats(X):
    """(B,64,128) dB log-mel -> summary statistics over time (level, variation, peaks, modulation)."""
    e = X.mean(1)
    return np.concatenate([X.mean(2), X.std(2), X.max(2), X.min(2),
                           np.stack([e.std(1), np.abs(np.diff(e, axis=1)).mean(1), e.max(1) - e.mean(1)], 1)], 1)


class LiteBackend:
    name = "lite (scikit-learn)"

    def fit(self, S, n_comp=32):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        tr, va = S["train"], S["val"]
        self.sc = StandardScaler().fit(_feats(tr["X"]))
        self.pca = PCA(n_comp, random_state=0).fit(self.sc.transform(_feats(tr["X"])))
        z = lambda X: self.pca.transform(self.sc.transform(_feats(X)))
        self.clf = LogisticRegression(C=1.0, max_iter=3000).fit(z(tr["X"]), tr["ya"])
        self.maha = Mahalanobis().fit(z(tr["X"]), tr["ya"]).calibrate(z(va["X"]))
        return self

    def predict(self, X):
        emb = self.pca.transform(self.sc.transform(_feats(np.asarray(X))))
        pa = self.clf.predict_proba(emb)
        return pa, occ_from_act(pa), emb

    def novelty(self, emb):
        return self.maha.score(emb)

    def save(self):
        C.MODEL_DIR.mkdir(exist_ok=True)
        with open(C.LITE_PATH, "wb") as f: pickle.dump(self.__dict__, f)
        return self

    @classmethod
    def load(cls):
        o = cls()
        with open(C.LITE_PATH, "rb") as f: o.__dict__.update(pickle.load(f))
        return o


# ----------------------------------------------------------------------------- CNN + LSTM (PyTorch)
def build_torch_model():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, n_act=len(C.ACTIVITIES), n_occ=4, hidden=128, emb=128):
            super().__init__()
            blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            self.cnn = nn.Sequential(*blk(1, 16), *blk(16, 32), *blk(32, 64))      # (B,1,64,128) -> (B,64,8,16)
            self.lstm = nn.LSTM(64 * 8, hidden, batch_first=True)                  # 16 time steps x 512
            self.fc = nn.Sequential(nn.Linear(hidden * 2, emb), nn.ReLU(), nn.Dropout(0.3))
            self.act, self.occ = nn.Linear(emb, n_act), nn.Linear(emb, n_occ)

        def forward(self, x):
            f = self.cnn(x)                                                         # (B,64,8,16)
            f = f.permute(0, 3, 1, 2).flatten(2)                                    # (B,16,512)
            o, _ = self.lstm(f)
            e = self.fc(torch.cat([o[:, -1], o.mean(1)], 1))          # last state + mean
            return self.act(e), self.occ(e), e

    return Net()


class TorchBackend:
    name = "CNN+LSTM (PyTorch)"

    def __init__(self, model, norm, maha, device="cpu"):
        self.model, self.mean, self.std, self.maha, self.dev = model, norm[0], norm[1], maha, device

    def predict(self, X):
        import torch
        self.model.eval(); pa, po, em = [], [], []
        X = np.asarray(X, np.float32)
        with torch.no_grad():
            for i in range(0, len(X), 128):
                x = ((torch.from_numpy(X[i:i + 128]) - self.mean) / self.std).unsqueeze(1).to(self.dev)
                la, lo, e = self.model(x)
                pa.append(la.softmax(1).cpu().numpy()); po.append(lo.softmax(1).cpu().numpy()); em.append(e.cpu().numpy())
        return np.concatenate(pa), np.concatenate(po), np.concatenate(em)

    def novelty(self, emb):
        return self.maha.score(emb)

    def save(self):
        import torch
        C.MODEL_DIR.mkdir(exist_ok=True)
        torch.save(dict(state=self.model.state_dict(), mean=self.mean, std=self.std, maha=self.maha), C.CKPT_PATH)
        return self

    @classmethod
    def load(cls):
        import torch
        ck = torch.load(C.CKPT_PATH, map_location="cpu", weights_only=False)
        m = build_torch_model(); m.load_state_dict(ck["state"])
        return cls(m, (ck["mean"], ck["std"]), ck["maha"], "cpu")


def load_backend(pref="auto"):
    if pref in ("auto", "torch") and torch_available() and C.CKPT_PATH.exists():
        return TorchBackend.load()
    if pref in ("auto", "lite") and C.LITE_PATH.exists():
        return LiteBackend.load()
    return None
