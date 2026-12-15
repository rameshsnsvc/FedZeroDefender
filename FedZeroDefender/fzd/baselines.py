import numpy as np
import torch
from torch import nn
from sklearn.svm import OneClassSVM
from scipy.stats import weibull_min
from .evaluation import report
from .local import windows


def pooled(c, d, seed, out, dev):
    method = c["method"]
    rng = np.random.default_rng(seed)
    train = np.flatnonzero(d.mark)
    test = np.r_[d.test, d.zero]
    if method in ["svm", "autoencoder"]:
        train = train[d.y[train] == 0]
    if not len(train):
        raise ValueError("No labelled benign examples")
    if method == "svm":
        ids = rng.permutation(train)[: c.get("svm_cap", 10000)]
        model = OneClassSVM(nu=0.05).fit(d.x[d.w[ids]].reshape(len(ids), -1))

        def score(rows):
            return -model.decision_function(d.x[d.w[rows]].reshape(len(rows), -1))

    else:
        ae = method == "autoencoder"
        net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(400, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 400 if ae else 2),
        ).to(dev)
        opt = torch.optim.Adam(net.parameters())
        for _ in range(c["rounds"]):
            order = rng.permutation(train)
            for j in range(0, len(order), c["batch"]):
                b = order[j : j + c["batch"]]
                x = windows(d, b, dev)
                z = net(x)
                loss = (
                    nn.functional.mse_loss(z, x.flatten(1))
                    if ae
                    else nn.functional.cross_entropy(
                        z, torch.as_tensor(d.y[b], device=dev).long()
                    )
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save(net.state_dict(), out / "pooled.pt")

        @torch.no_grad()
        def logits(rows):
            x = windows(d, rows, dev)
            v = net(x)
            return (
                ((v - x.flatten(1)) ** 2).mean(1).cpu().numpy()
                if ae
                else v.cpu().numpy()
            )

        if ae:
            score = logits
        else:
            from scipy.special import softmax

            fit = train[:10000]
            z = logits(fit)
            fits = []
            for label in [0, 1]:
                a = z[(d.y[fit] == label) & (z.argmax(1) == label)]
                if len(a) < 3:
                    a = z[d.y[fit] == label]
                if not len(a):
                    raise ValueError("OpenMax needs both classes")
                center = a.mean(0)
                tail = np.sort(np.linalg.norm(a - center, axis=1))[-20:] + 1e-8
                fits.append((center, weibull_min.fit(tail, floc=0)))

            def score(rows):
                z = logits(rows)
                adj = z.copy()
                for i, (center, fit) in enumerate(fits):
                    weight = weibull_min.cdf(np.linalg.norm(z - center, axis=1), *fit)
                    adj[:, i] *= 1 - weight * (z.argmax(1) == i)
                return 1 - softmax(np.c_[adj, (z - adj).sum(1)], axis=1)[:, 0]

    def batches(ids):
        return np.concatenate(
            [score(ids[j : j + 2048]) for j in range(0, len(ids), 2048)]
        )

    threshold = np.quantile(batches(d.audit[d.y[d.audit] == 0]), 0.95)
    return report(d, batches(test), out, threshold)
