"""Standalone checkpoint validation, external transfer and latency measurement."""

from pathlib import Path
import argparse, json, time
from types import SimpleNamespace
import torch, numpy as np, pandas as pd, yaml
from fzd import data, local, evaluation
from fzd.models import Detector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--target")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="transfer")
    args = p.parse_args()
    dev = args.device
    torch.set_num_threads(2)
    ck = torch.load(args.run / "model.pt", map_location=dev, weights_only=True)
    m = Detector(ck["config"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    example = torch.zeros(1, 10, 40, device=dev)
    with torch.no_grad():
        times = []
        for _ in range(110):
            start = time.perf_counter()
            m(example).item()
            times.append(1000 * (time.perf_counter() - start))
    print("Batch-one latency ms (p50, p95)", np.percentile(times[10:], [50, 95]))
    if args.target:
        c = yaml.safe_load(Path(args.target).read_text())
        d = data.load(c)
        scaler = json.loads((args.run / "scaler.json").read_text())
        cols = scaler["columns"]
        missing = set(cols) - set(d.columns)
        if missing:
            raise ValueError(f"Map the following source features first: {missing}")
        x = np.zeros((len(d) + 1, 40), np.float32)
        x[:-1] = np.clip(
            (d[cols].to_numpy() - scaler["low"])
            / (np.array(scaler["high"]) - scaler["low"]),
            0,
            1,
        )
        w, _ = data.context(d, np.zeros(len(d), int), ck["config"].get("dp", False))
        prob = local.predict(m, SimpleNamespace(x=x, w=w), np.arange(len(d)), dev)
        out = Path(args.out)
        out.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(dict(family=d.family, score=prob)).to_csv(
            out / "external.csv", index=False
        )
        scores = evaluation.scores((d.family != "benign").values, prob)
        print(scores)
        (out / "external.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
