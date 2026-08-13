# Example data

This directory contains small public datasets used only to demonstrate the package input contract.

## `multimodal_demo/`

The multimodal demo is split into three deliberately tiny CSV files:

- `chemistry.csv`: named reconstruction targets;
- `psd.csv`: particle-size-distribution targets whose column names are particle diameters;
- `meteorology.csv`: auxiliary conditioning variables.

These files are interface smoke-test data. They are not a scientific benchmark and should not be used to assess reconstruction accuracy or uncertainty calibration.

For real applications, provide your own chemistry, PSD, and meteorological files following the same schema.
