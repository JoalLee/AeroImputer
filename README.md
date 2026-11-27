# AeroImputer

AeroImputer jointly fills gaps in hourly aerosol chemistry and particle size distributions (PSD). It uses the thesis model, a mask-routed axial encoder with a patch-level variational latent and separate chemistry and PSD temporal decoders.

## Install

```bash
git clone https://github.com/JoalLee/AeroImputer.git
cd AeroImputer
pip install -e ".[dev]"
```

AeroImputer 0.2 uses new training settings and checkpoint bundles. Train a new bundle from your input data when migrating from Graph-Temporal VAE.

## Train and impute

Run a small smoke example with the bundled CSVs. The short window and single epoch are for checking the interface.

```bash
aeroimputer train \
  --chem-csv examples/data/multimodal_demo/chemistry.csv \
  --psd-csv examples/data/multimodal_demo/psd.csv \
  --met-csv examples/data/multimodal_demo/meteorology.csv \
  --train-config examples/multimodal_train_config.example.json \
  --output checkpoints/aerosol.pt

aeroimputer impute \
  --chem-csv examples/data/multimodal_demo/chemistry.csv \
  --psd-csv examples/data/multimodal_demo/psd.csv \
  --met-csv examples/data/multimodal_demo/meteorology.csv \
  --bundle checkpoints/aerosol.pt \
  --inference-config examples/inference_config.example.json \
  --output-format both --output-dir outputs/demo

aeroimputer inspect-bundle --bundle checkpoints/aerosol.pt
```

Provide at least one target modality. Files share a timestamp column named `time` by default, with an hourly grid and empty cells for missing values. Supply target concentrations in original units and positive numeric PSD diameter column names. When provided, wind speed and direction (`WS`, `WD`) are converted to Cartesian components. The saved bundle records the fitted feature order for inference.

For chemistry measurements below the detection limit, pass `--detection-limits` with a JSON mapping of chemistry column names to limits in input units. With a `--censor-flags` CSV, the timestamp and 0/1 columns provide explicit censoring labels. Without that CSV, finite values strictly below a configured limit are classified as censored. Supply the flags again at inference when using explicit labels.

`impute` returns concentration-scale summaries. Measured values are preserved. A censored value is marked in the output and its summaries are bounded by its known detection limit. By default, all missing chemistry cells and all incomplete PSD hours enter as queries. The PSD encoder only sees whole measured spectra, and individually measured bins are preserved in the output. For controlled evaluation, pass `--query-mask` with a boolean NumPy array in timestamp and saved target order. Values at specified queries are withheld from the encoder, and other missing cells remain unavailable to its attention keys.

## Python

```python
from aeroimputer import InferenceConfig, TrainConfig, fit_multimodal, impute_multimodal

bundle = fit_multimodal(
    chemistry="chem.csv",
    psd="psd.csv",
    meteorology="met.csv",
    output="checkpoints/aerosol.pt",
    config=TrainConfig(),
)
filled = impute_multimodal(
    chemistry="chem.csv",
    psd="psd.csv",
    meteorology="met.csv",
    bundle=bundle,
    config=InferenceConfig(),
)
```

The functions also accept pandas DataFrames. Use `aeroimputer validate-data` to check input alignment and column names.

## Model and evaluation

- **Representation.** The default window is 168 hours. With the thesis schema, 230 PSD bins are represented by one level and 32 frozen B-spline coefficients. Together with 32 chemistry variables, the encoder has 65 tokens per hour.
- **Encoder and decoders.** Two axial blocks mix temporal and cross-variable evidence. Learned pooling produces 56 patch posteriors of dimension 64. The chemistry and PSD FiLM-TCN decoders each read the full patch latent and the hourly meteorology and calendar channels.
- **Training.** The model learns from artificially hidden cells and visible cells, with separate MIT and ORT losses and a warmed-up Gaussian KL penalty. Chemistry uses Gaussian and interval likelihoods. PSD uses squared error and a detached Gaussian variance loss. The fixed evaluation mask is excluded before fitting target scalers and the PSD basis. The trainer redraws gaps per epoch and saves the final epoch.
- **Inference.** The default is 100 posterior and decoder-noise draws per window with empirical 95% prediction intervals. Position-weighted sample pooling combines overlapping windows. The report includes the number of contributing windows and draws, and gap-support diagnostics.
- **Scope.** The default natural-gap query policy and the thesis's fixed evaluation-mask policy provide different information to attention. The public smoke example verifies the software path. It provides no accuracy or calibration estimate for real observations.

The repository ships reusable code and small public examples. The thesis measurements, fitted checkpoints, and result exports are research artifacts.

## Development

The installed package lives in `aeroimputer/`. The original model lives in
`legacy_graph_vae/` for source-tree regression tests.

```bash
python -m pytest
python examples/minimal_forward.py
```
