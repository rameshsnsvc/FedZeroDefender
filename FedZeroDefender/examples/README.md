# CPU verification evidence

All examples here use generated numerical fixtures. No result is a measurement on CIC-IDS2017 or any external benchmark.

The demo files are from the packaged code, seed 0, three clients and twelve rounds. The detector snapshot can be loaded with python evaluate.py examples. Plots in the demo are rendered at the lower demonstration resolution.

encrypted_round.csv records a separate full-vector two-client smoke test during development on an earlier, lower-signal generated fixture. It used one round, batch 256, no pretraining, block noise multiplier 0.58, fitted nonprivate preprocessing and actual 2048-bit Paillier encryption for both the detector and generator. The two rows describe the same approximately 301-second round. Their byte counts are per-client uploads. The classifier predicted only benign in this very short run. The purpose was to verify the combined path and runtime, not detection performance. Values in conditional_epsilon do not establish a flow-level privacy guarantee.

In addition, one-round CPU checks exercised the 11 comparator paths and the ablation suite during development. Real-data replication, CUDA, Colab, asynchronous networks, physical edge hardware and the full ten-run study remain unverified.
