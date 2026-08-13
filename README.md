# Graph-Temporal VAE

Graph-Temporal VAE is a reusable Python package for uncertainty-aware multivariate time-series imputation with temporal convolution, feature-level graph learning, probabilistic latent representations, and heteroscedastic decoding.

This repository contains the reusable software package, tests, generic examples, and public documentation. Study-specific datasets, experiment configurations, ablation records, benchmark results, trained checkpoints, and manuscript artifacts are intentionally excluded.

## Features

- Conditional temporal VAE models for multivariate time series.
- Feature-level graph attention for learning relationships among reconstruction variables.
- Dilated temporal convolution for local and multi-scale temporal structure.
- Heteroscedastic probabilistic outputs and Monte-Carlo inference.
- Separate chemistry, particle-size-distribution (PSD), and meteorological input contracts.
- Schema-aware checkpoint bundles that preserve preprocessing and feature ordering.
- Dynamic masking and held-out evaluation utilities.
- Python API and command-line interface.

## Installation

```bash
git clone https://github.com/JoalLee/graph-temporal-vae.git
cd graph-temporal-vae
pip install -e ".[dev]"
```

## Minimal model usage

```python
import torch
from graph_temporal_vae import ImputationVAE_Graph

model = ImputationVAE_Graph(
    target_dim=8,
    aux_dim=4,
    window_size=48,
    latent_dim=16,
    hidden_dims=[32, 32],
    encoder_layers=2,
    decoder_layers=2,
    n_graph_heads=2,
    n_chem=4,
)

x = torch.randn(2, 48, 8)
cond = torch.randn(2, 48, 4)
mask = torch.randint(0, 2, (2, 48, 8)).float()

model.eval()
with torch.no_grad():
    recon_mean, recon_logvar, mu, logvar, graph_attention = model(x, cond, mask)

print(recon_mean.shape)
```

See `examples/minimal_forward.py` for a runnable example.

## Multimodal data contract

The preferred interface supplies modalities separately:

- `--chem-csv`: chemistry reconstruction targets.
- `--psd-csv`: PSD reconstruction targets; non-time column names are interpreted as positive particle diameters and sorted numerically.
- `--met-csv`: auxiliary conditioning variables.
- `--timestamp-col`: shared timestamp column, default `time`.
- Missing values are represented by empty CSV cells / `NaN`.

At least one reconstruction modality is required. Input files are aligned by timestamp, the resolved feature schema is persisted in the checkpoint bundle, and inference validates new data against that training-time schema.

When meteorological inputs contain wind speed/direction (`WS`, `WD`), the loader converts them to Cartesian components (`wind_u`, `wind_v`) so circular direction values are not passed directly to the model.

## CLI

Validate data:

```bash
graph-temporal-vae validate-data \
  --chem-csv data/chemistry.csv \
  --psd-csv data/psd.csv \
  --met-csv data/meteorology.csv \
  --timestamp-col time \
  --expected-frequency 1h
```

Train:

```bash
graph-temporal-vae train \
  --chem-csv data/chemistry.csv \
  --psd-csv data/psd.csv \
  --met-csv data/meteorology.csv \
  --chem-transform log1p --chem-scaler standard \
  --psd-transform log1p --psd-scaler robust \
  --met-transform none --met-scaler standard \
  --window-size 48 --stride 24 \
  --epochs 200 \
  -o checkpoints/run1.pt
```

Impute:

```bash
graph-temporal-vae impute \
  --bundle checkpoints/run1.pt \
  --chem-csv data/new_chemistry.csv \
  --psd-csv data/new_psd.csv \
  --met-csv data/new_meteorology.csv \
  --inference-config examples/inference_config.example.json \
  --output-format both \
  --output-dir outputs/run1_impute
```

Inspect a checkpoint bundle:

```bash
graph-temporal-vae inspect-bundle --bundle checkpoints/run1.pt
```

## Python API

```python
import pandas as pd
from graph_temporal_vae import (
    InferenceConfig,
    ModalityPreprocessing,
    PreprocessingConfig,
    TrainConfig,
    fit_multimodal,
    impute_multimodal,
)

chem = pd.read_csv("data/chemistry.csv")
psd = pd.read_csv("data/psd.csv")
met = pd.read_csv("data/meteorology.csv")

preprocessing = PreprocessingConfig(
    chemistry=ModalityPreprocessing(transform="log1p", scaler="standard"),
    psd=ModalityPreprocessing(transform="log1p", scaler="robust"),
    meteorology=ModalityPreprocessing(transform="none", scaler="standard"),
)

config = TrainConfig(
    timestamp_col="time",
    preprocessing=preprocessing,
    window_size=48,
    stride=24,
)

bundle = fit_multimodal(
    chemistry=chem,
    psd=psd,
    meteorology=met,
    output="checkpoints/run1.pt",
    config=config,
)

result = impute_multimodal(
    chemistry=chem,
    psd=psd,
    meteorology=met,
    bundle=bundle,
    config=InferenceConfig(n_mc_samples=50),
)
```

## Evaluation and diagnostics

`examples/heldout_eval.py` provides generic held-out evaluation for compatible bundles. Plotting and training diagnostics under `scripts/` are intended to operate on user-provided runs rather than reproduce a particular study.

## Example data

`examples/data/multimodal_demo/` contains a deliberately tiny interface smoke-test dataset for demonstrating the multimodal file contract. It is not a benchmark dataset and should not be used for scientific evaluation.

## Development

```bash
pytest
python examples/minimal_forward.py
```

CI tests Python 3.10–3.12 and verifies that the built wheel can be installed and imported in a clean environment.

## Repository boundary

This public repository does **not** include:

- private or study-specific datasets;
- experiment-specific training configurations;
- ablation or benchmark result records;
- study-specific preprocessing and orchestration scripts;
- trained checkpoints or generated research outputs;
- manuscript, thesis, or unpublished research notes.

## License

See `LICENSE`.

## Citation

Citation information will be added after publication.
