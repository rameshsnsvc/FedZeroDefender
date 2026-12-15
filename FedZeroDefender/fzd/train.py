from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
import pandas as pd
from . import data, security
from .models import Detector, Generator, Critic, pretrain
from .local import windows, predict, local
from .aggregation import Trust, put, vector, combine
from .evaluation import report


def train(c, d, seed, out, dev):
    rng = np.random.default_rng(seed)
    k = c["clients"]
    method = c["method"]
    m = Detector(c).to(dev)
    G = Generator(len(d.known)).to(dev)
    if c.get("pretrain", 0):
        pretrain(m, d, dev, rng, c["pretrain"])
    critics = [Critic(len(d.known)) for _ in range(k)]
    trust = Trust(k)
    tau = 0.95
    logs = []
    size = len(vector(m))
    if c.get("he") and not c.get("coupled", True):
        raise ValueError("Uncoupled ablation requires plaintext aggregation")
    if c.get("he"):
        clients, server, audit = security.setup(k)
    bank = windows(d, d.ref, dev).flatten(1)
    ref = None
    if len(bank) > 1:
        dist = torch.cdist(bank, bank)
        dist.fill_diagonal_(torch.inf)
        ref = (bank, torch.quantile(dist.amin(1), 0.05))
    fixed = method in (
        "fedavg",
        "fedprox",
        "trim",
        "krum",
        "fixmatch",
        "fedadam",
        "scaffold",
        "cnn",
        "central",
    )
    if method == "scaffold":
        ctrl = np.zeros((k, size), np.float32)
        global_ctrl = np.zeros(size, np.float32)
    u = v = 0.0
    previous = {}
    for t in range(c["rounds"]):
        start = perf_counter()
        mom = []
        packets = []
        log = []
        vals = []
        available = (
            np.flatnonzero(trust.low < 3)
            if c.get("quarantine", True) and not fixed
            else np.arange(k)
        )
        if not len(available):
            raise RuntimeError("All clients quarantined")
        ii = np.sort(
            rng.choice(
                available,
                max(1, int(np.ceil(len(available) * c.get("participation", 1.0)))),
                replace=False,
            )
        )
        base = vector(m)
        for i in ii:
            config = dict(c)
            if method == "scaffold":
                config["correction"] = torch.tensor(global_ctrl - ctrl[i], device=dev)
            model, gen, mu, stats = local(
                m, G, critics[i], d, d.ids[i], config, t, tau, rng, dev, ref
            )
            x = vector(model)
            if c.get("gan", True):
                x = np.r_[x, vector(gen)]
            if i < c.get("faults", 0):
                # Offline fault-injection fixture. No network access.
                x = x + rng.normal(0, 0.05, x.shape).astype("float32")
            if c.get("stale") and i in previous and rng.random() < 0.25:
                x, previous[i] = previous[i], x
            elif c.get("stale"):
                previous[i] = x
            if c.get("he"):
                p = clients[i].upload(audit.public, t, x)
                server.verify(p, t)
                audit.verify(p, t)
                packets.append(p)
                x = audit.read(p.payload, len(x))
                stats["bytes"] = 512 * len(p.payload) + len(p.signature) + 28 + 16
            else:
                stats["bytes"] = x.nbytes + 16
            vals.append(x)
            mom.append(mu)
            log.append(
                dict(
                    stats,
                    round=t + 1,
                    client=i,
                    tau=tau,
                    fault=int(i < c.get("faults", 0)),
                )
            )
        V = np.asarray(vals)
        a = np.zeros(len(ii))
        if fixed:
            w = np.array([len(d.ids[i]) for i in ii], float)
            w /= w.sum()
        else:
            w, a = trust.decide(V[:, :size], ii, d, deepcopy(m), dev, c)
        for j, i in enumerate(ii):
            log[j].update(
                weight=w[j], anomaly=a[j], trust=trust.ts[i], excluded=int(w[j] == 0)
            )
        if w.sum():
            if c.get("he"):
                encrypted, total = server.combine(audit.public, packets, w)
                result = audit.read(encrypted, V.shape[1], total)
            else:
                result = combine(V, w, method, c.get("krum_f", 1))
            if method == "fedadam":
                delta = result - base
                u = 0.9 * u + 0.1 * delta
                v = 0.99 * v + 0.01 * delta**2
                result = base + 0.001 * u / (np.sqrt(v) + 0.001)
            if method == "scaffold":
                ctrl[ii] += (
                    (base - V) / np.array([r["steps"] * 0.001 for r in log])[:, None]
                    - global_ctrl
                ).astype(np.float32)
                global_ctrl = ctrl.mean(0)
            put(m, result[:size])
            if c.get("gan", True):
                put(G, result[size:] if c.get("coupled", True) else V[:, size:].mean(0))
            # Plain runs recompute BatchNorm statistics on the audit shard after aggregation.
            if not c.get("dp"):
                with torch.no_grad():
                    m.train()
                    for layer in m.modules():
                        if isinstance(layer, torch.nn.BatchNorm1d):
                            layer.reset_running_stats()
                            layer.momentum = None
                    for j in range(0, len(d.audit), 256):
                        m(windows(d, d.audit[j : j + 256], dev))
                    m.eval()
            if c.get("adaptive", True):
                mean, second = w @ np.asarray(mom)
                tau = float(
                    np.clip(mean + 0.5 * np.sqrt(max(0, second - mean**2)), 0.85, 0.97)
                )
        timing = perf_counter() - start
        for row in log:
            row["round_seconds"] = timing
        if c.get("checkpoint_every", 0) and (t + 1) % c["checkpoint_every"] == 0:
            torch.save(
                {"model": m.state_dict(), "config": c, "families": d.known},
                out / f"detector_{t+1}.pt",
            )
        logs.extend(log)
        pd.DataFrame(logs).to_csv(out / "rounds.csv", index=False)
        print(
            f"{method} seed {seed} round {t+1}/{c['rounds']} accepted {sum(w>0)}/{len(ii)}",
            flush=True,
        )
    torch.save(
        {
            "model": m.state_dict(),
            "config": c,
            "families": d.known,
            "generator": G.state_dict() if c.get("gan", True) else None,
        },
        out / "model.pt",
    )
    p = predict(m, d, np.r_[d.test, d.zero], dev)
    res = report(d, p, out)
    l = pd.DataFrame(logs)
    res["bytes_per_round"] = l.groupby("round").bytes.sum().mean()
    if l.fault.any():
        res["fault_recall"] = l.excluded[l.fault == 1].mean()
        res["benign_exclusion"] = l.excluded[l.fault == 0].mean()
        res["exclusion_precision"] = (
            l.fault[l.excluded == 1].mean() if l.excluded.any() else 0.0
        )
    if c.get("explain"):
        from .explain import explain

        explain(m, d, out, dev, c)
    return res
