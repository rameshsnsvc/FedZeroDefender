"""Temporal Grad-CAM and Monte Carlo permutation Shapley values over columns."""

import numpy as np
import pandas as pd
import torch
from .local import windows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def explain(m, d, out, dev, c):
    m.eval()
    rng = np.random.default_rng(20)
    ids = np.r_[
        d.test[d.y[d.test] == 0][:4],
        d.test[d.y[d.test] == 1][:4],
        *[d.zero[d.family[d.zero] == a][:2] for a in d.hold],
    ]
    x = windows(d, ids, dev)
    with torch.backends.cudnn.flags(enabled=False):
        logits, feat = m(x, cam=True)
        grad = torch.autograd.grad(logits.sum(), feat)[0]
        cam = (grad.mean(2, keepdim=True) * feat).sum(1).relu().detach().cpu().numpy()
    with torch.no_grad():
        phi = torch.zeros(len(ids), 40, device=dev)
        base = windows(d, d.ref[:100], dev).mean(0)
        for _ in range(c.get("permutations", 16)):
            order = rng.permutation(40)
            mask = torch.as_tensor(
                np.argsort(order)[None, :] < np.arange(41)[:, None], device=dev
            )
            a = torch.where(mask[:, None, None, :], x[None], base)
            prob = m(a.flatten(0, 1)).sigmoid().view(41, -1)
            phi[:, torch.tensor(order, device=dev)] += prob.diff(dim=0).T / c.get(
                "permutations", 16
            )
        changed = x.clone()
        for i, r in enumerate(phi.abs().topk(5).indices):
            changed[i, :, r] = base[:, r]
        drop = m(x).sigmoid() - m(changed).sigmoid()
        np.savez(
            out / "explanations.npz",
            rows=ids,
            cam=cam,
            shap=phi.cpu().numpy(),
            deletion_change=drop.cpu().numpy(),
            base=float(m(base[None]).sigmoid()),
        )
        pd.DataFrame(phi.cpu().numpy(), columns=d.cols, index=ids).to_csv(
            out / "shap.csv"
        )
        plt.figure(figsize=(6, 4))
        plt.imshow(cam, aspect="auto", cmap="magma")
        plt.xlabel("Flow position")
        plt.ylabel("Sample")
        plt.colorbar()
        for name in ["gradcam", "shap"]:
            if name == "shap":
                pd.Series(phi.abs().mean(0).cpu().numpy(), index=d.cols).nlargest(
                    12
                ).sort_values().plot.barh(xlabel="Mean absolute Shapley value")
            plt.tight_layout()
            for fmt in ["png", "pdf"]:
                plt.savefig(out / (name + "." + fmt), dpi=c.get("dpi", 600))
            plt.close()
