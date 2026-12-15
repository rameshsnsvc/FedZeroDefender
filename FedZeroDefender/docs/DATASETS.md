# Data and transfer protocol

Supply one CSV or a directory containing only CSV files from a single coherent release. Each file needs a header and an attack-family column. A binary label alone cannot identify unseen families. Column names are lowercased and punctuation is stripped. The loader reads Latin-1 and takes the intersection of numeric columns across files. Review mixed-type columns, timestamp units, redundant IDs, attack indicators and label aliases before running. Set exclude in YAML to remove any additional leakage columns. A named label_column takes precedence over automatic family detection. The loader ignores IP metadata, IDs and labels as features. Invalid rows and exact duplicates are removed. Categorical fields explicitly listed in YAML are hashed to 16 indicators each. At least 40 usable columns are required.

## CIC-IDS2017

Use the labelled flow export containing Source IP and Timestamp. The machine-learning-only CSV release may omit these fields. Supply a directory of uncompressed files. The five held-out keys are webbruteforce, webxss, infiltration, sqlinjection and heartbleed. Web attack spelling variants are normalised. Inspect distribution.csv and counts.json. Counts depend on release, metadata, duplicates and rounding. The program never changes counts to force agreement.

Each training client is assigned using a Dirichlet draw per known family, with a two-row minimum. Sampling of labels follows partitioning. For plain runs, nine predecessor slots follow the source timeline. Rows from another client or split become zero padding. The zero-day subset may use earlier known test context. Training cannot use test context. Privacy mode instead creates sequences within each silo and splits them into disjoint blocks. Audit and benign reference shards are reserved from validation and may be smaller than 10,000 and 2,000 on small datasets. In partition.npz nonnegative values identify clients. Negative codes -1, -2, -3, -4 and -5 identify unused validation, known test, held-out test, benign reference and audit rows respectively.

Set single_flow explicitly when there are no reliable source/time fields. This places one flow at the final position with nine zeros. Report this as a distinct non-temporal protocol. Temporal mode requires calendar timestamps and trains on Monday to Wednesday with a validation split. It evaluates Thursday and Friday families first seen after Wednesday. Set dayfirst to match the source calendar.

## Other benchmarks

configs/datasets.yaml supplies editable CSV profiles for CSE-CIC-IDS2018, UNSW-NB15, TON_IoT and Edge-IIoTset. These are proposed holdouts for the secondary datasets. The uploaded manuscript ends before their precise evaluation settings. Adapt names, available features, date formats and categories for the selected release. No external dataset has been bundled or validated. For a separate within-dataset run use for example

```bash
python main.py --config configs/research.yaml --dataset UNSW-NB15 --out results/unsw
```

For frozen transfer use a target YAML containing data, label_column and a rename dictionary mapping target names to source feature names. Set single_flow only if appropriate. Explicitly reconcile physical units and definitions before mapping. The target must provide the same 40 source features. Use the features list in the training YAML to restrict source selection to comparable features before training. evaluate.py fails on missing features and uses only the saved source scaler. It reports binary external metrics across all target flows.

```bash
python evaluate.py results/p12/full/seed_0 --target configs/target.yaml --out results/transfer
```

For example a target config can start with

```yaml
data: data/CSE-CIC-IDS2018
label_column: Label
single_flow: true
rename:
  Tot Fwd Pkts: Total Fwd Packets
  Tot Bwd Pkts: Total Backward Packets
```

Provide all necessary mappings. In a heterogeneous transfer study ensure window semantics agree as well.
