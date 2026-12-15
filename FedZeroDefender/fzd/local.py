import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torch import optim
from copy import deepcopy
from .security import epsilon


def windows(d, idx, dev):
    return torch.as_tensor(d.x[d.w[idx]], device=dev)


@torch.no_grad()
def predict(m, d, ids, dev):
    m.eval()
    return np.concatenate(
        [
            m(windows(d, ids[i : i + 1024], dev)).sigmoid().cpu().numpy()
            for i in range(0, len(ids), 1024)
        ]
    )


def balance(d, idx, rng):
    marked = idx[d.mark[idx]]
    extra = []
    for a in np.unique(d.code[marked]):
        if a < 0:
            continue
        z = marked[d.code[marked] == a]
        n = int(np.ceil(len(marked) * 0.05)) - len(z)
        if n <= 0 or len(z) < 2:
            continue
        # Neighbours selected on the target flow. Interpolate matching windows.
        nn = NearestNeighbors(n_neighbors=min(6, len(z))).fit(d.x[z])
        i = rng.integers(len(z), size=n)
        j = nn.kneighbors(d.x[z[i]], return_distance=False)[:, 1:]
        extra.extend(zip(z[i], z[j[np.arange(n), rng.integers(j.shape[1], size=n)]]))
    return extra


def groups(d, idx):
    s = idx[np.argsort(d.b[idx])]
    return np.split(s, np.flatnonzero(np.diff(d.b[s])) + 1)


def local(global_m, global_g, critic, d, idx, c, t, tau, rng, dev, reference):
    m = deepcopy(global_m).train()
    G = deepcopy(global_g)
    C = critic.to(dev)
    dp = c.get("dp", False)
    gan = c.get("gan", True)
    batch = c.get("batch", 256)
    teacher = global_m.eval()
    n = len(d.known)
    params = list(m.parameters()) + (list(C.parameters()) if gan else [])
    opt = optim.Adam(params, lr=0.001)
    go = optim.Adam(G.parameters(), lr=0.0001, betas=(0.5, 0.9))
    blocks = groups(d, idx) if dp else None
    q = min(1, batch / 10 / len(blocks)) if dp else 1
    steps = int(np.ceil(1 / q if dp else len(idx) / batch))
    z = c.get("noise", 0.58)
    stats = c.get("stats_noise", 200.0)
    if dp:
        # Poisson subsampling, fresh randomness independent of experiment seeds.
        import secrets

        private = np.random.default_rng(secrets.randbits(128))
        gen = torch.Generator(device=dev).manual_seed(secrets.randbits(63))
        mom = np.zeros(2)
        for i in range(0, len(idx), 1024):
            b = idx[i : i + 1024]
            p = predict(teacher, d, b, dev)
            u = np.maximum(p, 1 - p) * (~d.mark[b])
            mom += [u.sum(), (u * u).sum()]
        mom = (
            (mom + private.normal(size=2) * stats * np.sqrt(2) * 10) / len(blocks) / 10
        )
    else:
        ul = idx[~d.mark[idx]]
        if len(ul):
            p = predict(teacher, d, ul, dev)
            u = np.maximum(p, 1 - p)
            mom = [u.mean(), (u * u).mean()]
        else:
            mom = [tau, tau**2]
    extra = balance(d, idx, rng) if not dp and c.get("smote", True) else []
    shuffled = rng.permutation(idx)
    pl = synthetic = 0
    losses = []
    crit = []
    gl = []

    def objective(b, pairs):
        nonlocal pl, synthetic
        x = windows(d, b, dev)
        y = torch.as_tensor(d.y[b], device=dev)
        l = torch.as_tensor(d.mark[b], device=dev)
        attack = l & (y > 0)
        with torch.no_grad():
            p = teacher(x).sigmoid()
            conf = torch.maximum(p, 1 - p)
            chosen = (~l) & (conf > tau)
            pl += int(chosen.sum())
            pieces = []
            if pairs:
                a, h = zip(*pairs)
                pieces.append(
                    torch.lerp(
                        windows(d, list(a), dev),
                        windows(d, list(h), dev),
                        torch.rand(len(a), 1, 1, device=dev),
                    )
                )
            count = (
                int(c.get("ratio", 0.2) * int(attack.sum()) + rng.random())
                if gan
                else 0
            )
            if count:
                fake = global_g(
                    torch.randint(n, (count,), device=dev), c.get("mix", True)
                )
                ok = teacher(fake).sigmoid() >= 0.1
                if reference:
                    bank, cut = reference
                    ok &= torch.cdist(fake.flatten(1), bank).amin(1) >= cut
                pieces.append(fake[ok])
                synthetic += int(ok.sum())
        logits = m(x)
        sup = logits[l]
        target = y[l]
        if pieces and sum(map(len, pieces)):
            f = m(torch.cat(pieces))
            sup = torch.cat([sup, f])
            target = torch.cat([target, torch.ones_like(f)])
        loss = (
            F.binary_cross_entropy_with_logits(sup, target)
            if len(sup)
            else logits.sum() * 0
        )
        if c.get("pl", True) and chosen.any():
            loss = loss + min(1, t / 10) * F.binary_cross_entropy_with_logits(
                logits[chosen], (p[chosen] > 0.5).float(), weight=conf[chosen]
            )
        if c.get("consistency", True) and (~l).any():
            u = x[~l]
            perturb = (u + 0.01 * torch.randn_like(u)).clamp(0, 1) * (
                torch.rand_like(u) > 0.05
            )
            loss = loss + 0.5 * F.mse_loss(logits[~l].sigmoid(), m(perturb).sigmoid())
        if "correction" in c:
            loss = (
                loss
                + (
                    torch.nn.utils.parameters_to_vector(m.parameters())
                    * c["correction"]
                ).sum()
            )
        if c.get("method") == "fedprox":
            loss = loss + 0.005 * sum(
                (v - w.detach()).square().sum()
                for v, w in zip(m.parameters(), teacher.parameters())
            )
        if gan and attack.any():
            dc = C.objective(
                x[attack], torch.as_tensor(d.code[b], device=dev)[attack], G
            )
            crit.append(dc.item())
            loss = loss + dc
        losses.append(loss.item())
        return loss

    for j in range(steps):
        progress = (t * steps + j) / max(1, c["rounds"] * steps - 1)
        opt.param_groups[0]["lr"] = (
            0.001
            if "correction" in c
            else 1e-5 + 0.5 * (0.001 - 1e-5) * (1 + np.cos(np.pi * progress))
        )
        opt.zero_grad(set_to_none=True)
        if dp:
            acc = [torch.zeros_like(v) for v in params]
            for h in np.flatnonzero(private.random(len(blocks)) < q):
                b = blocks[h]
                opt.zero_grad(set_to_none=True)
                objective(
                    b, balance(d, b, rng) if c.get("smote", True) else []
                ).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                for a, v in zip(acc, params):
                    if v.grad is not None:
                        a.add_(v.grad)
            for a, v in zip(acc, params):
                v.grad = (a + z * torch.randn(a.shape, generator=gen, device=dev)) / (
                    q * len(blocks)
                )
        else:
            b = shuffled[j * batch : (j + 1) * batch]
            objective(b, extra[j::steps]).backward()
        opt.step()
        if gan:
            a = torch.randint(n, (min(64, batch),), device=dev)
            go.zero_grad()
            lg = -C(G(a), a).mean()
            lg.backward()
            go.step()
            gl.append(lg.item())
    C.cpu()
    log = dict(size=len(idx), steps=steps)
    if dp:
        log.update(
            q=q,
            conditional_epsilon=epsilon(
                q,
                (t + 1) * steps,
                z,
                t + 1,
                stats=stats,
                hist_noise=c.get("hist_noise", 50) if c.get("hist_bounds") else np.inf,
            ),
        )
    else:
        log.update(
            loss=np.mean(losses),
            accepted=pl,
            synthetic=synthetic,
            smote=len(extra),
            critic=np.mean(crit or [0]),
            generator=np.mean(gl or [0]),
        )
    return m, G, np.array(mom), log
