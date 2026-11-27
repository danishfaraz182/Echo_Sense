"""Train the CNN + LSTM (PyTorch).      python -m scripts.train --epochs 30

Falls back to the scikit-learn baseline automatically if PyTorch is not installed.
Training uses NORMAL room sounds only; unusual events are never seen in training.
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from echosense.backends import TorchBackend, LiteBackend, build_torch_model, torch_available
from echosense.config import CKPT_PATH, LITE_PATH
from echosense.dataset import load_splits
from echosense.ood import Mahalanobis


def specaugment(x, torch):
    """Random gain shift + time mask + frequency mask (on a batch (B,1,F,T))."""
    b, _, f, t = x.shape
    x = x + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4
    for i in range(b):
        if torch.rand(1) < 0.5:
            w = int(torch.randint(4, 16, (1,))); s = int(torch.randint(0, f - w, (1,)))
            x[i, :, s:s + w, :] = 0
        if torch.rand(1) < 0.5:
            w = int(torch.randint(6, 24, (1,))); s = int(torch.randint(0, t - w, (1,)))
            x[i, :, :, s:s + w] = 0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()

    S = load_splits(a.per_class, a.seed, a.real)
    if not torch_available():
        print("PyTorch not installed -> training the scikit-learn baseline instead.\n"
              "(install it with:  pip install torch   to train the CNN+LSTM)")
        LiteBackend().fit(S).save(); print("saved", LITE_PATH); return

    import torch, torch.nn as nn
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training CNN+LSTM on {dev} | train={len(S['train']['X'])} val={len(S['val']['X'])}")

    mean, std = float(S["train"]["X"].mean()), float(S["train"]["X"].std() + 1e-6)
    model = build_torch_model().to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    norm = lambda X: ((torch.from_numpy(X) - mean) / std).unsqueeze(1)
    Xtr, Xva = norm(S["train"]["X"]), norm(S["val"]["X"])
    ya, yo = torch.from_numpy(S["train"]["ya"]), torch.from_numpy(S["train"]["yo"])
    vya = torch.from_numpy(S["val"]["ya"])

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * ((len(Xtr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state = 0.0, None

    for ep in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr)); tot = 0.0; t0 = time.time()
        for i in range(0, len(Xtr), a.batch):
            idx = perm[i:i + a.batch]
            xb = specaugment(Xtr[idx].clone(), torch).to(dev)
            la, lo, _ = model(xb)
            loss = ce(la, ya[idx].to(dev)) + 0.5 * ce(lo, yo[idx].to(dev))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            vacc = float(np.mean([(model(Xva[j:j + 128].to(dev))[0].argmax(1).cpu() == vya[j:j + 128]).float().mean().item()
                                  for j in range(0, len(Xva), 128)]))
        if vacc >= best:
            best, best_state = vacc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep:3d}/{a.epochs}  loss {tot/len(Xtr):.3f}  val_acc {vacc:.3f}  ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    be = TorchBackend(model.cpu(), (mean, std), None, "cpu")
    _, _, emb_tr = be.predict(S["train"]["X"])
    _, _, emb_va = be.predict(S["val"]["X"])
    be.maha = Mahalanobis().fit(emb_tr, S["train"]["ya"]).calibrate(emb_va)
    be.save()
    print(f"best val_acc {best:.3f}  -> saved {CKPT_PATH}")


if __name__ == "__main__":
    main()
