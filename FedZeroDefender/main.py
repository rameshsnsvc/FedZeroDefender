import argparse, json, os, random

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
from pathlib import Path
import numpy as np
import pandas as pd
import torch, yaml
from fzd import data, train, baselines, evaluation

SUP = dict(pl=False, gan=False, consistency=False, adaptive=False)
ABL = {
    "no_" + x: {x: False}
    for x in [
        "cnn",
        "lstm",
        "attention",
        "pretrain",
        "smote",
        "pl",
        "gan",
        "consistency",
        "adaptive",
        "filter",
        "trust",
        "coupled",
    ]
}
ABL.update(mad={"mad": True}, backbone=SUP)
BASE = [
    "fedavg",
    "fedprox",
    "krum",
    "trim",
    "scaffold",
    "fedadam",
    "fixmatch",
    "cnn",
    "svm",
    "autoencoder",
    "openmax",
]


def variants(c, exp):
    if exp == "ablation":
        return dict(full={}, **ABL)
    if exp == "baselines":
        return {k: {} for k in ["full"] + BASE}
    if exp == "privacy":
        return {
            "dp_" + str(z): dict(dp=True, he=c.get("he", False), noise=z, pretrain=0)
            for z in [0.52, 0.58, 0.67, 1.04]
        }
    if exp == "robustness":
        return {
            name: dict(clients=20, faults=2, **opts)
            for name, opts in [
                ("full", {}),
                ("mad", dict(mad=True)),
                ("uncoupled", dict(coupled=False)),
                ("unfiltered", dict(filter=False, trust=False, quarantine=False)),
            ]
        }
    if exp == "scalability":
        return {
            "k"
            + str(k): dict(
                clients=k, rounds=80 if k >= 20 else 50, participation=0.8, stale=True
            )
            for k in [10, 20, 50, 100]
        }
    if exp == "temporal":
        return {"temporal": dict(temporal=True)}
    if exp == "all":
        v = dict(full={}, **ABL)
        v.update({k: {} for k in BASE})
        return v
    if exp not in ["full", *ABL, *BASE]:
        raise ValueError("Unknown experiment " + exp)
    return {exp: ABL.get(exp, {})}


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset")
    p.add_argument("--config", default="configs/demo.yaml")
    p.add_argument("--data")
    p.add_argument("--out", default="results")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", default="full")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(args)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.dataset:
        profiles = yaml.safe_load(Path("configs/datasets.yaml").read_text())
        cfg.update(profiles[a.dataset])
        cfg["data"] = "data/" + a.dataset
    if a.data:
        cfg["data"] = a.data
    for item in a.set:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    torch.set_num_threads(cfg.get("threads", 2))
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(a.seed, a.seed + a.runs):
        for method, opts in variants(cfg, a.experiment).items():
            c = dict(cfg, method=method)
            c.update(opts)
            if method in BASE:
                if c.get("he") or c.get("dp"):
                    raise ValueError(
                        "Use plaintext comparison config for baseline experiments"
                    )
                c.update(SUP, smote=False, pretrain=0)
                if method == "fixmatch":
                    c.update(pl=True, consistency=True)
                if method == "cnn":
                    c.update(lstm=False, attention=False)
            if (
                c["rounds"] < 1
                or c["clients"] < 1
                or c["batch"] < 1
                or not 0 < c.get("participation", 1) <= 1
            ):
                raise ValueError("Invalid training settings")
            if c.get("dp") and c.get("pretrain"):
                raise ValueError("Skip-gram must be off for block DP")
            if c.get("dp") and not c.get("public_scaler") and not c.get("hist_bounds"):
                print(
                    "Conditional accounting only. Non-private fitted preprocessing.",
                    flush=True,
                )
            if not c.get("data"):
                print("GENERATED DEMO DATA", flush=True)
            out = root / method / f"seed_{seed}"
            out.mkdir(parents=True, exist_ok=True)
            if (out / "config.json").exists():
                raise FileExistsError(
                    f"{out} already used. Select a fresh --out folder."
                )
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            d = data.prepare(c, seed, out)
            if c.get("data") and not c.get("temporal") and d.hold == data.HOLD:
                counts = dict(
                    cleaned=len(d.y),
                    train=len(d.train),
                    test=len(d.test),
                    zero=len(d.zero),
                    benign_test=int((d.y[d.test] == 0).sum()),
                )
                expected = dict(
                    cleaned=2522362,
                    train=1764120,
                    test=504035,
                    zero=2190,
                    benign_test=419297,
                )
                (out / "counts.json").write_text(
                    json.dumps(dict(actual=counts, expected=expected), indent=2)
                )
                if counts != expected:
                    print("Counts differ from Table 2. Check counts.json.")
            (out / "config.json").write_text(json.dumps(c, indent=2))
            if method == "cnn":
                d.ids = [d.train]
                c["clients"] = 1
            f = (
                baselines.pooled
                if method in ("svm", "autoencoder", "openmax")
                else train.train
            )
            res = f(c, d, seed, out, a.device)
            print(json.dumps(res), flush=True)
            rows.append(dict(seed=seed, method=method, **res))
            evaluation.summary(pd.DataFrame(rows), root)
            if c.get("plots", False):
                evaluation.plots(out, c.get("dpi", 600))


if __name__ == "__main__":
    main()
