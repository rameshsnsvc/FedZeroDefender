# FedZeroDefender

## Trust-Aware Federated Learning Framework for Zero-Day Intrusion Detection

FedZeroDefender is an advanced cybersecurity framework designed to detect known and previously unseen network attacks using federated learning, semi-supervised deep learning, trust-aware aggregation, privacy-preserving mechanisms, and Explainable Artificial Intelligence (XAI).

The framework integrates the FedZeroNet intrusion detection model with collaborative learning across multiple clients, enabling intelligent network threat detection and robust model aggregation.

## Overview

Traditional intrusion detection systems face challenges in identifying previously unseen attacks, handling limited labelled data, protecting sensitive information, and maintaining reliable collaborative learning.

FedZeroDefender addresses these challenges by integrating deep learning, federated intelligence, adaptive trust management, secure parameter aggregation, and explainable decision-making into a unified framework.

## Key Features

- Zero-day intrusion detection
- Federated semi-supervised learning
- FedZeroNet deep learning architecture
- CNN-LSTM-based feature learning
- Multi-head attention mechanism
- Confidence-based pseudo-labelling
- Conditional Wasserstein GAN with Gradient Penalty
- Adaptive trust-aware aggregation
- Malicious client update detection
- Client quarantine mechanism
- Differential privacy mechanisms
- Paillier homomorphic encryption
- Explainable Artificial Intelligence
- Non-IID client data distribution
- Cross-dataset evaluation
- Temporal attack detection
- CPU and GPU execution support
- Automated performance evaluation
- Comparative model analysis
- Ablation and robustness analysis

## System Architecture

```text
Network Flow Dataset
        |
        v
Data Preprocessing
        |
        v
Feature Selection and Normalization
        |
        v
Non-IID Client Data Partitioning
        |
        v
Federated Client Training
        |
        +-----------------------------+
        |                             |
        v                             v
FedZeroNet Detector          Semi-Supervised Learning
        |                             |
        +-------------+---------------+
                      |
                      v
             Local Model Updates
                      |
                      v
           Privacy and Security Layer
                      |
                      v
           Trust-Aware Aggregation
                      |
                      v
              Global FedZeroNet
                      |
                      v
           Zero-Day Attack Detection
                      |
                      v
        Explainability and Evaluation
```

## FedZeroNet Model Architecture

FedZeroNet combines convolutional neural networks, recurrent learning, and attention mechanisms to identify complex network traffic patterns.

The model consists of:

- Input feature representation
- Linear feature projection
- Convolutional feature extraction
- Long Short-Term Memory (LSTM)
- Four-head attention mechanism
- Mean pooling
- Binary classification layer

```text
Input Network Features
          |
          v
Linear Feature Projection
          |
          v
Convolutional Layers
          |
          v
LSTM Layer
          |
          v
Multi-Head Attention
          |
          v
Mean Pooling
          |
          v
Classification Layer
          |
          v
Normal / Malicious
```

The standard FedZeroNet detector contains 246,529 trainable parameters.

## Core Framework Modules

### 1. Data Preprocessing

- Network flow data loading
- Missing and invalid value handling
- Duplicate record removal
- Numerical feature extraction
- Attack-family label normalization
- Information Gain feature ranking
- Chi-Square feature ranking
- Feature normalization
- Training, validation, and testing partitioning

### 2. Federated Learning

The federated learning module enables multiple clients to collaboratively train a global intrusion detection model.

- Local client model training
- Non-IID data partitioning
- Global model distribution
- Local parameter updates
- Trust-weighted model aggregation
- Iterative global model optimization

### 3. Semi-Supervised Learning

The semi-supervised learning module improves learning from limited labelled network traffic records.

- Confidence-based pseudo-labelling
- Adaptive confidence thresholds
- Consistency regularization
- Conditional WGAN-GP
- Minority-class balancing
- Unlabelled data utilization

### 4. Trust-Aware Aggregation

The trust management module evaluates client contributions before updating the global model.

- Client update anomaly scoring
- Adaptive trust calculation
- Suspicious update filtering
- Median Absolute Deviation filtering
- Trust-weighted parameter aggregation
- Malicious client quarantine
- Global model protection

### 5. Privacy-Preserving Learning

The privacy and security module supports secure collaborative model training through:

- Differential privacy mechanisms
- Gradient clipping
- Noise injection
- Rényi Differential Privacy accounting
- 2048-bit Paillier homomorphic encryption
- Signed model updates
- Encrypted parameter transport

Privacy guarantees depend on the selected configuration, preprocessing, and threat-model assumptions.

### 6. Zero-Day Intrusion Detection

The framework evaluates intrusion detection performance by withholding selected attack families during training and evaluating them during testing.

The detector classifies network flows into:

- Normal network traffic
- Malicious network traffic

Previously unseen attack families are evaluated separately to measure zero-day detection capability.

### 7. Explainable Artificial Intelligence

FedZeroDefender incorporates explainability techniques to improve the interpretability of intrusion detection decisions.

- Temporal Grad-CAM
- Permutation-based Shapley values
- Feature contribution analysis
- Attack-family performance visualization
- Client trust visualization

## Supported Datasets

| Dataset | Application |
|---------|-------------|
| CIC-IDS2017 | Network intrusion detection |
| CSE-CIC-IDS2018 | Large-scale network attack detection |
| UNSW-NB15 | Modern network intrusion detection |
| TON_IoT | Internet of Things security |
| Edge-IIoTset | Edge and Industrial IoT security |

Dataset profiles are available in `configs/datasets.yaml`.

External datasets must be downloaded separately and configured according to the required feature and label formats.

For detailed dataset preparation, refer to [Dataset Documentation](docs/DATASETS.md).

## Zero-Day Attack Families

The CIC-IDS2017 configuration evaluates the following held-out attack families:

| Attack Family | Category |
|---------------|----------|
| Web Brute Force | Web application attack |
| Web XSS | Cross-site scripting |
| Infiltration | Network infiltration |
| SQL Injection | Database-oriented attack |
| Heartbleed | Security vulnerability exploitation |

These attack families are excluded from model training and evaluated during testing.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| PyTorch | Deep learning implementation |
| NumPy | Numerical computation |
| Pandas | Data preprocessing |
| Scikit-learn | Machine learning and evaluation |
| SciPy | Statistical analysis |
| Matplotlib | Performance visualization |
| PyYAML | Configuration management |
| Cryptography | Security operations |
| Paillier Encryption | Encrypted parameter transport |
| GMPY2 | High-performance arithmetic |
| PyTest | Automated testing |

## Project Structure

```text
FedZeroDefender/
|
|-- fzd/
|   |-- __init__.py
|   |-- data.py
|   |-- models.py
|   |-- local.py
|   |-- train.py
|   |-- aggregation.py
|   |-- security.py
|   |-- evaluation.py
|   |-- explain.py
|   |-- baselines.py
|
|-- configs/
|   |-- demo.yaml
|   |-- research.yaml
|   |-- privacy.yaml
|   |-- robustness.yaml
|   |-- scalability.yaml
|   |-- datasets.yaml
|
|-- docs/
|   |-- DATASETS.md
|   |-- METHODS.md
|   |-- PRIVACY.md
|   |-- tested-versions.txt
|
|-- examples/
|   |-- README.md
|   |-- model.pt
|   |-- metrics.csv
|   |-- rounds.csv
|   |-- encrypted_round.csv
|   |-- scaler.json
|   |-- config.json
|   |-- verification.txt
|   |-- confusion.png
|   |-- families.png
|   |-- gradcam.png
|   |-- shap.png
|   |-- trust.png
|
|-- notebooks/
|   |-- FedZeroDefender_Colab.ipynb
|
|-- tests/
|   |-- test_core.py
|
|-- main.py
|-- run_demo.py
|-- run_experiments.py
|-- evaluate.py
|-- check_security.py
|-- requirements.txt
|-- CITATION.cff
|-- .gitignore
|-- README.md
```

## System Requirements

- Python 3.11 or Python 3.12
- Windows, Linux, or macOS
- CPU or CUDA-compatible GPU
- Sufficient RAM for the selected dataset
- Python package manager (pip)

Large-scale datasets and multi-run experiments require additional computational resources.

## Installation

### Step 1: Download the Project

Download and extract the FedZeroDefender project.

Open a terminal inside the project directory.

```bash
cd FedZeroDefender
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

#### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

#### Linux or macOS

```bash
source .venv/bin/activate
```

### Step 4: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run the demonstration using:

```bash
python run_demo.py
```

The demonstration configuration includes:

| Parameter | Configuration |
|-----------|---------------|
| Network flow records | 1,750 |
| Federated clients | 3 |
| Communication rounds | 12 |
| Labelled data | 10% |
| Held-out attack families | 5 |
| Samples per held-out family | 20 |

The demonstration runs locally without external dataset downloads after dependency installation.

The included demonstration uses numerical test fixtures for software verification. Its metrics are not external benchmark results.

## Run with CPU

```bash
python main.py --config configs/demo.yaml --device cpu
```

## Run on Benchmark Dataset

Place the selected dataset inside the data directory.

```text
data/
|-- CIC-IDS2017/
|-- CSE-CIC-IDS2018/
|-- UNSW-NB15/
|-- TON_IoT/
|-- Edge-IIoTset/
```

Run the CIC-IDS2017 configuration:

```bash
python main.py --config configs/research.yaml --data data/CIC-IDS2017 --out results/p12 --runs 10
```

Run the UNSW-NB15 configuration:

```bash
python main.py --config configs/research.yaml --dataset UNSW-NB15 --out results/unsw
```

Dataset paths and feature configurations can be customized in the YAML configuration files.

## Experiment Execution

### Backbone Analysis

```bash
python main.py --config configs/research.yaml --experiment backbone --out results/p5 --runs 10
```

### Ablation Analysis

```bash
python main.py --config configs/research.yaml --experiment ablation --out results/ablation --runs 10
```

### Baseline Comparison

```bash
python main.py --config configs/research.yaml --experiment baselines --out results/comparison --runs 10
```

### Robustness Analysis

```bash
python main.py --config configs/robustness.yaml --experiment robustness --out results/p4 --runs 10
```

### Scalability Analysis

```bash
python main.py --config configs/scalability.yaml --experiment scalability --out results/scale
```

### Temporal Analysis

```bash
python main.py --config configs/research.yaml --experiment temporal --out results/time
```

### Privacy-Preserving Training

```bash
python main.py --config configs/privacy.yaml --out results/p3
```

### Privacy Budget Analysis

```bash
python main.py --config configs/privacy.yaml --experiment privacy --out results/budgets --set he=false
```

### Encrypted Block Training

```bash
python main.py --out results/block_check --set rounds=1 clients=2 batch=256 plots=false explain=false pretrain=0 dp=true he=true
```

Encrypted training requires additional computational time compared with standard training.

## Baseline Models

FedZeroDefender supports comparative evaluation with the following approaches:

| Model | Approach |
|-------|----------|
| FedAvg | Federated Averaging |
| FedProx | Proximal Federated Learning |
| Coordinate Trimming | Robust Aggregation |
| Krum | Robust Client Update Selection |
| SCAFFOLD-style | Control Variate Learning |
| FedAdam | Adaptive Federated Optimization |
| FixMatch-style | Semi-Supervised Learning |
| Pooled CNN | Centralized Deep Learning |
| One-Class SVM | Anomaly Detection |
| Autoencoder | Reconstruction-Based Detection |
| OpenMax-style | Open-Set Recognition |

The baseline suite includes 11 comparison approaches. Certain approaches are adapted for network flow classification.

## Performance Evaluation

The framework supports the following evaluation measures:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Zero-Day Attack Detection Rate
- Macro-ZADR
- Micro-ZADR
- Attack-family recall
- Confusion matrix
- Client trust scores
- Communication overhead
- Local inference latency
- Statistical significance analysis

### Statistical Analysis

- Mean performance
- Sample standard deviation
- Student's t confidence intervals
- Wilcoxon signed-rank test
- Rank-biserial effect size
- Holm correction

## Results and Visualizations

### Confusion Matrix

![Confusion Matrix](examples/confusion.png)

The confusion matrix illustrates the classification performance for normal and malicious network traffic.

### Attack-Family Detection

![Attack Family Detection](examples/families.png)

The attack-family visualization presents detection performance across individual attack categories.

### Client Trust Analysis

![Client Trust Analysis](examples/trust.png)

The trust visualization presents client trust behaviour during federated communication rounds.

### Grad-CAM Visualization

![Grad-CAM Visualization](examples/gradcam.png)

Grad-CAM highlights temporal regions that contribute to the detector's classification decisions.

### Feature Importance Analysis

![SHAP Analysis](examples/shap.png)

The Shapley-value visualization identifies influential input features contributing to intrusion detection decisions.

The included visualizations represent the packaged demonstration configuration.

## Output Files

The demonstration outputs are stored under:

```text
results/demo_*/full/seed_0/
```

The framework provides the following output artifacts:

| Output File | Description |
|-------------|-------------|
| metrics.csv | Model performance metrics |
| model.pt | Trained model checkpoint |
| predictions.npz | Model predictions |
| rounds.csv | Federated communication logs |
| scaler.json | Feature normalization parameters |
| config.json | Execution configuration |
| partition.npz | Dataset partition information |
| distribution.csv | Dataset class distribution |
| counts.json | Dataset record counts |
| confusion.png | Confusion matrix |
| families.png | Attack-family evaluation |
| trust.png | Client trust visualization |
| gradcam.png | Temporal explanation |
| shap.png | Feature importance analysis |

Multi-run evaluations also provide:

- `runs.csv`
- `summary.csv`
- `paired.csv` when paired comparisons are available

## Model Evaluation

Evaluate the included model checkpoint:

```bash
python evaluate.py examples
```

Evaluate a benchmark-trained model:

```bash
python evaluate.py results/p12/full/seed_0
```

## Cross-Dataset Evaluation

Cross-dataset evaluation can be performed using a target dataset configuration.

```bash
python evaluate.py results/p12/full/seed_0 --target configs/target.yaml --out results/transfer
```

The target dataset must contain compatible features, units, and feature mappings.

## Automated Testing

Execute the automated test suite:

```bash
python -m pytest -q
```

## Security Verification

Execute the security verification module:

```bash
python check_security.py
```

The security module supports validation of encrypted parameter transport and signed update mechanisms.

## Configuration Management

| Configuration | Purpose |
|---------------|---------|
| demo.yaml | Quick demonstration |
| research.yaml | Extended model training |
| privacy.yaml | Privacy-preserving training |
| robustness.yaml | Robustness evaluation |
| scalability.yaml | Client scalability evaluation |
| datasets.yaml | Dataset configuration |

Custom parameters can be supplied using the `--set` option.

```bash
python main.py --out results/custom --set rounds=5 clients=3 batch=256
```

## Google Colab Support

A Jupyter notebook is available at:

```text
notebooks/FedZeroDefender_Colab.ipynb
```

To use the notebook:

1. Open Google Colab.
2. Upload the FedZeroDefender notebook.
3. Upload the project ZIP file.
4. Install the required dependencies.
5. Execute the notebook cells sequentially.
6. Review the performance metrics and visualizations.

## Reproducibility

FedZeroDefender supports configurable random seeds, recorded experiment settings, dataset partition tracking, and repeatable model evaluation.

- Default random seed: 0
- Ten-run evaluation: Seeds 0 through 9
- Configuration tracking
- Feature selection tracking
- Model checkpoint storage
- Prediction storage
- Statistical performance comparison

Privacy-enabled operations use fresh randomness. GPU execution may not provide bitwise-identical results.

## Applications

- Network intrusion detection systems
- Zero-day threat detection
- Internet of Things security
- Industrial IoT security
- Edge computing security
- Enterprise network monitoring
- Collaborative cybersecurity
- Privacy-preserving intrusion detection
- Intelligent threat analysis
- Explainable cybersecurity systems

## Implementation Scope

FedZeroDefender operates on numerical network flow records using an offline, sequential federated client simulation.

The framework does not capture live network traffic or require physical client devices.

The included CPU demonstration and security checks provide software verification evidence. External benchmark validation, GPU execution, distributed network deployment, and physical edge-device measurements remain to be verified.

## Documentation

- [Dataset Preparation](docs/DATASETS.md)
- [Implementation Methods](docs/METHODS.md)
- [Privacy and Security](docs/PRIVACY.md)
- [Environment Versions](docs/tested-versions.txt)
- [Example Outputs](examples/README.md)

## Citation

Citation information is available in the [CITATION.cff](CITATION.cff) file.

## Conclusion

FedZeroDefender provides an integrated framework for intelligent intrusion detection by combining federated learning, semi-supervised deep learning, adaptive trust management, privacy-preserving mechanisms, and explainable artificial intelligence.

The framework enables systematic evaluation of known and previously unseen network attacks while supporting configurable collaborative learning, security analysis, and model interpretability.

---

**FedZeroDefender — Trust-Aware Federated Intelligence for Zero-Day Intrusion Detection.**
