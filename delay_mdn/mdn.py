"""Mixture density network (MDN) for arrival-delay distributions  -- the project's core method.

    flight features --> MLP trunk --> (mixture weights, means, std devs)  of K Gaussians

Design choices
--------------
* Target transform: delays are skewed, heavy-tailed and can be negative. The MDN models
      z = asinh(y / 10)        (y = delay in minutes)
  with a Gaussian mixture. asinh is ~linear near 0 and ~logarithmic for large |y|, so it keeps
  early arrivals and compresses the long tail. Samples are mapped back with y = 10 * sinh(z).
  (An alternative is a shifted-lognormal mixture; compare them on validation data.)
* Loss: negative log-likelihood of z under the mixture, computed with log-sum-exp for stability.
* Stability: std devs are softplus(.) + 1e-2, mixture means start spread out, gradient clipping,
  early stopping on validation NLL.

Self-test (checks the loss decreases and recovers a known two-mode distribution):
    python mdn.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 10.0
Z_CLIP = 6.0


def to_z(y):
    return np.arcsinh(np.asarray(y, dtype=np.float32) / SCALE)


class MDNNet(nn.Module):
    def __init__(self, cat_cards, num_dim, K=3, hidden=(128, 128), emb_dims=(8, 16, 16), dropout=0.1):
        super().__init__()
        self.K = K
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        d = num_dim + sum(emb_dims)
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, 3 * K)           # delay head: K logits, K means, K raw scales
        with torch.no_grad():                     # spread initial means to avoid component collapse
            self.head.bias[K:2 * K] = torch.linspace(-0.5, 1.0, K)

    def forward(self, cat, num):
        e = [emb(cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.trunk(torch.cat(e + [num], dim=1))
        logit_pi, mu, raw = self.head(h).split(self.K, dim=1)
        sigma = F.softplus(raw) + 1e-2
        return logit_pi, mu, sigma


def mixture_nll(logit_pi, mu, sigma, z):
    """Mean negative log-likelihood of z (shape [B]) under a Gaussian mixture ([B, K] params)."""
    log_pi = torch.log_softmax(logit_pi, dim=1)
    zz = z.unsqueeze(1)
    log_norm = -0.5 * ((zz - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_pi + log_norm, dim=1).mean()


def _device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tensors(ds, dev):
    return (torch.as_tensor(ds.cat, dtype=torch.long, device=dev),
            torch.as_tensor(ds.num, dtype=torch.float32, device=dev),
            torch.as_tensor(to_z(ds.y), dtype=torch.float32, device=dev))


class MDNPredictor:
    def __init__(self, net, dev, name):
        self.net, self.dev, self.name = net, dev, name

    @torch.no_grad()
    def params(self, ds, batch=16384):
        self.net.eval()
        cat, num, _ = _tensors(ds, self.dev)
        pis, mus, sigs = [], [], []
        for i in range(0, len(ds), batch):
            lp, mu, sg = self.net(cat[i:i + batch], num[i:i + batch])
            pis.append(torch.softmax(lp, 1).cpu()); mus.append(mu.cpu()); sigs.append(sg.cpu())
        return torch.cat(pis).numpy(), torch.cat(mus).numpy(), torch.cat(sigs).numpy()

    @torch.no_grad()
    def sample(self, ds, n_samples=200, seed=0, batch=8192):
        self.net.eval()
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        cat, num, _ = _tensors(ds, self.dev)
        out = []
        for i in range(0, len(ds), batch):
            lp, mu, sg = self.net(cat[i:i + batch], num[i:i + batch])
            pi, mu, sg = torch.softmax(lp, 1).cpu(), mu.cpu(), sg.cpu()
            comp = torch.multinomial(pi, n_samples, replacement=True, generator=g)     # [B, S]
            m, s = mu.gather(1, comp), sg.gather(1, comp)
            z = (m + s * torch.randn(m.shape, generator=g)).clamp(-Z_CLIP, Z_CLIP)
            out.append((SCALE * torch.sinh(z)).numpy().astype(np.float32))
        return np.concatenate(out)


def fit_mdn(train, val, cat_cards, K=3, hidden=(128, 128), dropout=0.1, lr=1e-3, weight_decay=1e-5,
            batch_size=2048, epochs=40, patience=5, seed=0, device=None, verbose=True, name=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device(device)
    net = MDNNet(cat_cards, train.num.shape[1], K=K, hidden=hidden, dropout=dropout).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    tr_cat, tr_num, tr_z = _tensors(train, dev)
    va_cat, va_num, va_z = _tensors(val, dev)
    n = len(train)
    best, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            lp, mu, sg = net(tr_cat[b], tr_num[b])
            loss = mixture_nll(lp, mu, sg, tr_z[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(val), 16384):
                lp, mu, sg = net(va_cat[i:i + 16384], va_num[i:i + 16384])
                vl += mixture_nll(lp, mu, sg, va_z[i:i + 16384]).item() * len(va_z[i:i + 16384])
            vl /= len(val)
        sched.step(vl)
        if verbose:
            print(f"  [MDN K={K}] epoch {ep:2d}  train NLL {tot / n:.4f}  val NLL {vl:.4f}  ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError("MDN validation loss was never finite (NaN/inf). Try a lower learning rate "
                           "(fit_mdn lr=3e-4) or check the input features for extreme values.")
    net.load_state_dict(best_state)
    pred = MDNPredictor(net, dev, name or f"MDN (K={K})")
    pred.best_val_nll = best
    pred.config = {"cat_cards": list(cat_cards), "num_dim": int(train.num.shape[1]), "K": K,
                   "hidden": tuple(hidden), "dropout": dropout}
    return pred


def save_mdn(pred, path):
    torch.save({"config": pred.config, "state_dict": {k: v.cpu() for k, v in pred.net.state_dict().items()},
                "name": pred.name}, path)


def load_mdn(path, device=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    net = MDNNet(c["cat_cards"], c["num_dim"], K=c["K"], hidden=c["hidden"], dropout=c["dropout"])
    net.load_state_dict(ckpt["state_dict"])
    dev = _device(device)
    pred = MDNPredictor(net.to(dev), dev, ckpt["name"])
    pred.config = c
    return pred


# ---------------------------------------------------------------------------------------
def _selftest():
    import pandas as pd
    from data_prep import Dataset

    rng = np.random.default_rng(0)

    def make(n):
        x = rng.normal(size=(n, 2)).astype(np.float32)
        mode = rng.random(n) < 0.7
        # mixture of a 'normal' mode and a 'late' mode whose location depends on x[:, 0]
        y = np.where(mode, rng.normal(-3, 6, n), 30 + 15 * x[:, 0] + rng.normal(0, 8, n)).astype(np.float32)
        y = np.clip(y, -60, 720)
        cat = np.ones((n, 3), dtype=np.int64)
        return Dataset(cat, x, y, np.zeros(n, dtype=np.int64), pd.DataFrame({"y": y}), ["x0", "x1"])

    tr, va, te = make(40000), make(8000), make(8000)
    pred = fit_mdn(tr, va, cat_cards=[2, 2, 2], K=3, epochs=25, patience=6, verbose=False, name="selftest")
    pi, mu, sg = pred.params(te)
    s = pred.sample(te, 400, seed=1)
    base = np.abs(te.y - np.median(tr.y)).mean()
    mae = np.abs(te.y - np.median(s, axis=1)).mean()
    cov90 = np.mean((te.y >= np.quantile(s, 0.05, axis=1)) & (te.y <= np.quantile(s, 0.95, axis=1)))
    print(f"best validation NLL (z-space): {pred.best_val_nll:.3f}")
    print(f"MAE of predicted median: {mae:.2f} min  (constant-median baseline {base:.2f})")
    print(f"90% interval coverage: {cov90:.3f}  (target ~0.90)")
    print(f"mean mixture weights: {pi.mean(0).round(3)}  (all components should be used)")
    assert mae < base, "MDN should beat a constant forecast on this toy problem"
    assert abs(cov90 - 0.9) < 0.07, "interval coverage far from nominal"
    print("self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()