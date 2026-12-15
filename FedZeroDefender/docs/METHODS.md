# Implementation map

| Paper area | Implementation | Choices |
|---|---|---|
| 4.2 and 5.2 | fzd/data.py | Split first, reserve disjoint audit and benign shards, select features by summed IG and chi-square ranks. Train-only quantiles, labelled-only ranking. |
| 5.3 | fzd/models.py | Linear 40 to 64, two convolutions, LSTM, four-head attention and mean pooling. Binary logits with stable BCE. Plain detector has 246,529 parameters. |
| 5.4 | fzd/local.py | Confidence weighting, threshold clipping, ten-round ramp, masked and noisy consistency, conditional WGAN-GP and same-family interpolation. |
| 5.5 | fzd/aggregation.py and fzd/security.py | Mean-distance anomaly scores, fixed or MAD filters, exponential trust, signed packed updates and integer-order RDP. |
| 5.6 | fzd/train.py | Sequential client simulation. Local critics persist, detector and generator share admission weights. |
| 6 | fzd/evaluation.py | Saved per-flow predictions, per-family and pooled metrics, two-sided paired tests, plots and summary tables. |
| Explanations | fzd/explain.py | Temporal Grad-CAM on the final convolutional features and permutation-sampled Shapley values for 40 feature groups with a fixed benign mean baseline. |

## Engineering decisions

The uploaded paper ends at Section 6.4. The package implements a custom in-process engine. There is no PySyft dependency or live distributed orchestration. During simulation preparation the coordinator has access to the pooled data. Non-private skip-gram initialisation predicts adjacent feature tokens from 16 quantisation bins with rolled negatives, then averages token embeddings per column. The paper does not specify that mapping. The default is 500 pretraining steps for research. Local optimisers restart each round. The plain model recalibrates BatchNorm buffers on the audit shard, never on test data.

Conditional synthesis trains on labelled known attack windows, mixes two known embeddings, extrapolates latent codes, and rejects probable benign or close benign samples. The requested 20% is a stochastic target before rejection. Very small or singleton minority groups may yield no SMOTE neighbours. Teacher predictions come from the frozen broadcast detector. Consistency uses unlabeled examples even when no pseudo-label clears the threshold. Threshold updates use weighted first and second moments. The detector and generator are aggregated. Local critics stay on the client. No pseudo-label lists move between clients. The implementation uses the same trust gate for both parameter sets. The no_coupled ablation averages generator contributions independently. It does not separate the pseudo-label gradients already in the detector. Anomaly rejection is immediate. Three consecutive trust values below 0.5 trigger permanent quarantine. When a round rejects all submissions the global state is retained.

## Experiments

The main run covers P1 and P2 on one checkpoint. P3 enables block training and encryption. P4 uses random numerical update faults with standard deviation 0.05 on two out of twenty clients. This is a controlled resilience fixture. P5 removes pseudo-labelling, cWGAN-GP and consistency. The robustness suite compares the gate, MAD, uncoupled generator and unfiltered variants. Scalability models partial participation and one-step stale updates in a sequential simulator. It does not measure asynchronous network performance.

The ablation command runs 15 configurations including the full model. In addition, independently combine dp and he flags with pretrain disabled for the privacy and encryption controls. The all command runs ablations and plaintext comparators. Run the separate robustness, scalability, privacy and temporal commands for their distinct data requirements.

The 11 comparison modes include FedAvg, FedProx, coordinate trimming, Krum, SCAFFOLD-style control variates, FedAdam, FixMatch-style local learning, pooled CNN, one-class SVM, autoencoder and OpenMax-style recalibration. Some are flow-level adaptations. SCAFFOLD uses local Adam with a fixed learning rate. OpenMax uses a two-logit MLP and tail fitting, with unknown mass added to the attack score. One-class SVM uses up to 10,000 labelled benign samples. The pooled anomaly methods calibrate at the 95th percentile of benign audit scores. Krum needs at least five clients with the default f=1. Run the baseline suite with the five-client research config or explicitly override the three-client demo to clients=5.

The text names 17 of its claimed 19 methods. FedLAD, HBFL, FedNIDS, SAFE-IDS, F-OSFA, Zero-X, FedGenID and FedMatch are not supplied as replicas. Their complete specifications and reference list were absent. SCAFFOLD and FedAdam are supplementary comparisons. No generic models are relabelled as these published methods.

No physical Raspberry Pi energy readings, full published result tables, measured network performance, gradient inversion experiments or benchmark reproduction claims are included. The latency command measures local detector inference only. The figures reflect computed logs and the selected configuration. No paper results are embedded in the metric calculators.
