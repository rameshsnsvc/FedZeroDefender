# FedZeroDefender

An offline PyTorch implementation of the FedZeroNet detector and trust-coupled federated semi-supervised training loop for leave-family-out intrusion detection. The simulation runs clients sequentially on one machine. It uses numerical flow records only. It does not collect network traffic.

## Quick start

Extract the ZIP, open a terminal in the directory containing this README and use a clean Python 3.11 or 3.12 environment. On Windows use the Python launcher or substitute your interpreter path.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS instead
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_demo.py
python -m pytest -q
python check_security.py
```

The demo requires no downloads after dependencies are installed. It generates 1,750 numerical records and trains three virtual clients for twelve rounds. The model receives 10% labels. The five held-out families have 20 examples each. The generated records exercise the software and have no benchmark validity. The Colab notebook under notebooks/ accepts the original ZIP. For GPU use install a compatible PyTorch build first. Use `--device cpu` to force CPU operation.

Look under `results/demo_*/full/seed_0/` for metrics.csv, model.pt, predictions.npz, plots and round logs. Each demo creates a new directory. For other commands pick an unused output folder to avoid mixing experiments. For batch-one latency, replace RUN below with the path of a seed folder containing model.pt.

```bash
python evaluate.py RUN
```

## Benchmark runs

Supply labelled CSV files locally. Read [the data guide](docs/DATASETS.md) before training. Official benchmark data, trained benchmark weights and hardware measurements are excluded. Paths in the YAML files are relative to the project root.

```bash
python main.py --config configs/research.yaml --data data/CIC-IDS2017 --out results/p12 --runs 10
python main.py --config configs/research.yaml --experiment backbone --out results/p5 --runs 10
python main.py --config configs/research.yaml --experiment ablation --out results/ablation --runs 10
python main.py --config configs/research.yaml --experiment baselines --out results/comparison --runs 10
python main.py --config configs/robustness.yaml --experiment robustness --out results/p4 --runs 10
python main.py --config configs/scalability.yaml --experiment scalability --out results/scale
python main.py --config configs/research.yaml --experiment temporal --out results/time
python main.py --config configs/privacy.yaml --out results/p3
```

The last command exercises full encrypted block training. Read [privacy and assumptions](docs/PRIVACY.md) first. It can be very slow. Start with the short transport test. To run the four noise settings without encryption use the privacy configuration with `--experiment privacy --out results/budgets --set he=false`. For a short synthetic block-training check use the following command.

```bash
python main.py --out results/block_check --set rounds=1 clients=2 batch=256 plots=false explain=false pretrain=0 dp=true
```

Append `he=true` after those overrides to enable full 2048-bit Paillier transport. This is much slower than the small-vector test. The plaintext CPU and encrypted modes have different computational costs.

## Reproducibility

- Run IDs default to seed 0. Ten runs use 0 through 9. Non-private runs seed Python, NumPy and PyTorch. Noise and encryption use fresh randomness. Bitwise GPU reproducibility is not guaranteed.
- Each seed records the split and label masks, configuration, feature names, scaler and predictions. Raw identifiers and labels remain local. Treat run folders as sensitive research files.
- Root runs.csv contains per-run values. summary.csv contains means, sample standard deviations and Student t intervals. paired.csv is generated for at least two paired runs with the full model and another method. It includes two-sided Wilcoxon tests, rank-biserial effect sizes and Holm correction across the exported comparisons.
- Use `--set plots=false explain=false checkpoint_every=5` to reduce plotting and periodically save inference snapshots. Overrides follow all other flags. Experiment-specific settings take precedence. Training resumption is not implemented.
- The main CSV reports binary known-class scores and separate held-out recall. Macro-ZADR averages family recalls equally. Micro-ZADR pools held-out flows. Per-family ROC and F1 use the same benign test pool. The detector uses a strict probability threshold above 0.5. It predicts maliciousness, not the identity of a novel family.
- The implementation uses pandas in memory. Large CSV releases require substantial host RAM. Windows are gathered from row indices in mini-batches. The full ten-seed suite is intended for a workstation.

See [implementation scope](docs/METHODS.md) for model choices, baselines and departures from the paper. No manuscript performance values are used as generated results.
