"""Regression checks for the single shipped model and its public entry points."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aeroimputer import AeroImputer, InferenceConfig, fit_multimodal, impute_multimodal, load_bundle
from aeroimputer.cli import main
from aeroimputer.pipeline import TargetSpace, _fit_space, _reconstruction
from aeroimputer.contracts import DataSchema


@pytest.fixture(autouse=True)
def limit_torch_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(min(original, 2))
    yield
    torch.set_num_threads(original)


def test_thesis_geometry_and_unavailable_values_are_inert():
    model = AeroImputer(32, 230, 5, 33).eval()
    assert sum(p.numel() for p in model.parameters()) == 841_680
    value = torch.randn(1, 168, 65)
    visible = torch.rand(value.shape) > 0.3
    visible[:, :, -1] = False
    query = (~visible).clone()
    query[:, :, -1] = False
    censor = torch.zeros_like(visible)
    aux, time = torch.randn(1, 168, 5), torch.randn(1, 168, 6)
    with torch.inference_mode():
        mu, lv = model.encode(value, visible, query, censor, aux, time)
        mu_changed, lv_changed = model.encode(
            torch.where(visible, value, 9e4), visible, query, ~visible, aux, time,
        )
        out = model.decode(mu, aux, time)
    torch.testing.assert_close(mu, mu_changed, rtol=0, atol=0)
    torch.testing.assert_close(lv, lv_changed, rtol=0, atol=0)
    assert mu.shape == lv.shape == (1, 56, 64)
    assert torch.isfinite(mu).all()
    assert out.chem.shape == (1, 168, 32)
    assert out.psd.shape == (1, 168, 33)
    assert out.psd_logvar.shape == (1, 168, 230)


def test_psd_variance_targets_do_not_train_the_mean_or_decoder_state():
    model = AeroImputer(1, 2, 1, 2).eval()
    z = torch.randn(1, 2, 64, requires_grad=True)
    with torch.no_grad():
        model.psd_logvar.weight.fill_(0.1)
    out = model.decode(z, torch.ones(1, 6, 1), torch.ones(1, 6, 6))
    target = torch.cat((out.chem.detach(), out.psd.detach() + 3), dim=-1)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[..., 0] = False
    loss = _reconstruction(out, target, mask, torch.zeros_like(mask),
                           torch.zeros(1), torch.ones(1), TargetSpace(None, [], []), 1)
    mse = (out.psd - target[..., 1:]).square().mean()
    expected = torch.autograd.grad(mse, (z, model.decoder_psd.psd_head.bias), retain_graph=True)
    loss.backward()
    torch.testing.assert_close(z.grad, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(model.decoder_psd.psd_head.bias.grad, expected[1], rtol=0, atol=0)
    assert model.psd_logvar.bias.grad.abs().sum() > 0
    assert model.decoder.chem_head.weight.grad is None


def test_fit_codec_excludes_heldout_and_partly_observed_spectra():
    bins = np.geomspace(12, 2000, 230)
    schema = DataSchema(psd_cols=[str(d) for d in bins], psd_diameters_nm=bins.tolist())
    rng = np.random.default_rng(12)
    spectra = rng.normal(size=(64, 230))
    visible = np.ones_like(spectra, dtype=bool)
    visible[0] = False
    visible[1, 0] = False
    first, n = _fit_space(spectra, visible, schema)
    spectra[:2] = 100_000
    second, n_repeat = _fit_space(spectra, visible, schema)
    assert n == n_repeat == 62
    assert first.codec.n_tokens == 33
    assert first.metadata() == second.metadata()
    assert first.metadata() == TargetSpace.from_metadata(first.metadata()).metadata()


def test_cli_train_bundle_impute_and_keep_measured_bins(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    example = root / "examples"
    data = example / "data/multimodal_demo"
    inputs = ["--chem-csv", str(data / "chemistry.csv"), "--psd-csv", str(data / "psd.csv"),
              "--met-csv", str(data / "meteorology.csv")]
    path = tmp_path / "model.pt"
    assert main(["train", *inputs, "--train-config", str(example / "multimodal_train_config.example.json"),
                 "-o", str(path)]) == 0
    bundle = load_bundle(path)
    assert bundle["architecture"] == "f4ae_vae"
    assert np.isfinite(bundle["training_loss"][0])
    assert bundle["training_config"]["window_size"] == 24
    capsys.readouterr()
    assert main(["inspect-bundle", "--bundle", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["architecture"] == "f4ae_vae"
    assert main(["impute", *inputs, "--bundle", str(path), "--n-mc-samples", "4",
                 "--output-format", "both", "--output-dir", str(tmp_path)]) == 0

    result = pd.read_csv(tmp_path / "imputed_tidy.csv")
    measured = result[result.observation_state == "observed"]
    np.testing.assert_array_equal(measured.observed, measured.imputed_mean)
    assert (measured.imputed_std == 0).all()
    fills = result[result.is_imputed]
    assert not fills.empty and np.isfinite(fills[["imputed_mean", "q_lower", "q_upper"]]).all().all()
    assert (fills.q_lower <= fills.q_upper).all()
    wide = pd.read_csv(tmp_path / "imputed_psd.csv")
    assert wide.columns.tolist() == ["time", "12.0", "100.0"]


def test_fixed_evaluation_truth_does_not_change_scalers_or_predictions(tmp_path):
    times = pd.date_range("2025-01-01", periods=24, freq="h")
    chem = pd.DataFrame({"time": times, "SO2": np.linspace(1.2, 3.5, 24)})
    chem.loc[5, "SO2"] = 0
    supplied = np.zeros((24, 1), dtype=bool)
    supplied[4] = True
    config = dict(window_size=24, stride=12, epochs=1, device="cpu")
    args = dict(config=config, detection_limits={"SO2": 1.0}, holdout_mask=supplied)
    trained = fit_multimodal(chemistry=chem, output=tmp_path / "before.pt", **args)
    changed = chem.copy()
    changed.loc[4, "SO2"] = 1000
    repeated = fit_multimodal(chemistry=changed, output=tmp_path / "after.pt", **args)
    assert trained["target_scaler"] == repeated["target_scaler"]
    assert trained["training_loss"] == repeated["training_loss"]

    inference = InferenceConfig(n_mc_samples=4, device="cpu")
    result = impute_multimodal(chemistry=chem, bundle=trained, query_mask=supplied, config=inference)
    comparison = impute_multimodal(chemistry=changed, bundle=trained, query_mask=supplied, config=inference)
    pd.testing.assert_frame_equal(result, comparison)
    assert result.loc[4, "is_imputed"]
    assert result.loc[5, "observation_state"] == "censored"
    assert 0 <= result.loc[5, "q_lower"] <= result.loc[5, "q_upper"] <= 1.0
    with pytest.raises(ValueError, match="expected an AeroImputer"):
        load_bundle({"bundle_version": 3, "state_dict": {}})
