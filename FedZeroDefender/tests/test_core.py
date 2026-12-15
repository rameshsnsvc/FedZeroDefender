import torch, numpy as np, pandas as pd, pytest
from fzd import data, models, security, aggregation, evaluation
from cryptography.exceptions import InvalidSignature

torch.set_num_threads(2)


def test_architecture():
    m = models.Detector({})
    assert sum(p.numel() for p in m.parameters()) == 246529
    assert m(torch.zeros(2, 10, 40)).shape == (2,)


def test_windows(tmp_path):
    d = data.prepare(dict(clients=3, alpha=1.5), 0, tmp_path)
    assert len(d.zero) == 100 and not d.mark[d.zero].any()
    assert not set(d.audit) & set(d.ref)
    for i, rows in enumerate(d.ids):
        w = d.w[rows]
        assert np.all(d.g[w[w < len(d.g)]] == i)
    assert (d.w[:, -1] == np.arange(len(d.g))).all()
    assert set(d.family[d.train]).isdisjoint(data.HOLD)


def test_blocks(tmp_path):
    d = data.prepare(dict(clients=3, alpha=1.5, dp=True), 0, tmp_path)
    assert np.bincount(d.b).max() <= 10
    for b, w in zip(d.b, d.w):
        assert (d.b[w[w < len(d.b)]] == b).all()


def test_adapter(tmp_path):
    df = data.demo(4).rename(
        columns={"family": "Attack_cat", "time": "Stime", "src": "srcip"}
    )
    df["label"] = (df.Attack_cat != "benign").astype(int)
    df.to_csv(tmp_path / "x.csv", index=False)
    d = data.load(dict(data=str(tmp_path)))
    assert "label" not in d and "family" in d and len(d) == len(df)


def test_cipher():
    clients, s, a = security.setup(2)
    v = np.random.default_rng(42).uniform(-7, 7, (2, 120))
    packets = [c.upload(a.public, 2, x) for c, x in zip(clients, v)]
    for p in packets:
        s.verify(p, 2)
        a.verify(p, 2)
        with pytest.raises(ValueError):
            s.verify(p, 2)
    z, total = s.combine(a.public, packets, [0.25, 0.75])
    assert np.max(abs(a.read(z, 120, total) - np.array([0.25, 0.75]) @ v)) < 1e-5
    bad = clients[0].upload(a.public, 4, v[0])
    bad.payload[0] += 1
    with pytest.raises(InvalidSignature):
        s.verify(bad, 4)
    with pytest.raises(ValueError):
        security.encode([8])


def test_anomaly():
    a = np.zeros((10, 3))
    a[-1] = 10
    _, v = aggregation.anomaly(a)
    assert v[-1] > 0.6 and np.all(v[:-1] < 0.6)
    assert np.isfinite(aggregation.anomaly(a[:5])[1]).all()
    assert not aggregation.combine(a, np.ones(10) / 10, "trim").any()
    assert not aggregation.combine(a, np.ones(10) / 10, "krum").any()


def test_accounting():
    e = security.epsilon(0.005, 20, 1, 2)
    assert 0 < e < security.epsilon(0.005, 200, 1, 20)
    assert e > security.epsilon(0.005, 20, 2, 2)


def test_metric():
    r = evaluation.scores(np.array([0, 0, 1, 1]), np.array([0.1, 0.5, 0.9, 0.3]))
    assert r["accuracy"] == 0.75 and r["recall"] == 0.5 and r["specificity"] == 1


def test_gan():
    g = models.Generator(3)
    c = models.Critic(3)
    a = torch.tensor([0, 1, 2])
    x = g(a, True)
    assert x.shape == (3, 10, 40)
    c.objective(x.detach(), a, g).backward()
    assert c.emb.weight.grad is not None


def test_e2e(tmp_path):
    from main import main

    main(
        [
            "--out",
            str(tmp_path),
            "--set",
            "rounds=1",
            "batch=256",
            "plots=false",
            "explain=false",
        ]
    )
    out = tmp_path / "full" / "seed_0"
    ck = torch.load(out / "model.pt", weights_only=True, map_location="cpu")
    m = models.Detector(ck["config"])
    m.load_state_dict(ck["model"])
    assert np.isclose(pd.read_csv(out / "rounds.csv").weight.sum(), 1)
    assert np.load(out / "predictions.npz")["score"].shape == (430,)


def test_private_histogram(tmp_path):
    import json

    path = tmp_path / "bounds.json"
    path.write_text(json.dumps({f"f{i}": [-5, 7] for i in range(48)}))
    d = data.prepare(
        dict(clients=3, alpha=1.5, dp=True, hist_bounds=str(path)), 0, tmp_path
    )
    assert len(d.cols) == 40 and np.isfinite(d.x).all()


def test_zero_day_macro():
    from fzd.evaluation import scores

    assert scores(np.array([0, 1]), np.array([0.2, 0.8]))["auc"] == 1


def test_paired(tmp_path):
    rows = []
    for name, offset in [("full", 0.1), ("fedavg", 0)]:
        for i in range(10):
            r = dict(seed=i, method=name)
            r.update(
                dict.fromkeys(
                    "accuracy macro_f1 auc macro_zadr micro_zadr zero_macro_auc".split(),
                    0.6 + offset,
                )
            )
            rows.append(r)
    evaluation.summary(pd.DataFrame(rows), tmp_path)
    p = pd.read_csv(tmp_path / "paired.csv")
    assert len(p) == 6 and (p.holm >= p.p).all()
