"""Run the thesis model on one synthetic window in token space."""

import torch

from aeroimputer import AeroImputer


def main():
    model = AeroImputer(n_chem=32, n_psd_bins=230, n_aux=5, n_psd_codes=33).eval()
    values = torch.randn(1, 168, 65)
    visible = torch.rand_like(values) > 0.2
    query = ~visible
    censored = torch.zeros_like(visible)
    meteorology = torch.randn(1, 168, 5)
    calendar = torch.zeros(1, 168, 6)
    with torch.inference_mode():
        mean, logvar = model.encode(values, visible, query, censored, meteorology, calendar)
        prediction = model.decode(mean, meteorology, calendar)
    print("Posterior", mean.shape, logvar.shape)
    print("Chem centers", prediction.chem.shape)
    print("PSD coefficients", prediction.psd.shape)
    print("PSD bin log-variance", prediction.psd_logvar.shape)


if __name__ == "__main__":
    main()
