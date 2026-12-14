# Bitcoin price prediction · time series evaluation

Does a regression model using seven past returns improve on simply carrying the latest closing price forward? This project compares both methods on the same chronological holdout.

[Evaluation script](evaluate.py) · [Synthetic example](examples/synthetic.csv) · [Tests](test_evaluate.py)

## Run offline

From a Python virtual environment at the repository root, run

```bash
python -m pip install -r requirements.txt
python evaluate.py examples/synthetic.csv
python -m unittest -v
```

The example contains 90 artificial prices. It exercises the code without downloading market data. The expected split is 65 training pairs and 17 test pairs. Performance on this series says nothing about Bitcoin returns.

## Evaluate a local dataset

Supply a CSV with at least 40 unique dates and strictly positive closing prices. Use a consistent sampling interval. A step is one observation, so gaps in the series change the time horizon.

```csv
date,close
2024-01-01,100.00
2024-01-02,101.50
```

Run `python evaluate.py path/to/prices.csv`. The two rows above illustrate the format only.

| Stage | Method |
| --- | --- |
| Features | Seven consecutive log returns ending at the current close. |
| Target | The next observed log return, converted back into a price. |
| Split | Oldest 80% of pairs for fitting, latest 20% for testing, with no shuffling. |
| Comparison | Fixed ridge regression versus the last observed close. Each prediction uses prices known at that step. |
| Metrics | MAE and RMSE in the input price units. |

The tests check date order, target alignment, invalid prices, duplicate timestamps and whether later prices can change an earlier forecast.

## Original coursework

The [exploratory notebook](analysis.ipynb) covers additional market indicators, random forests, neural networks and PCA. Its historical results used random splits and full-sample preprocessing. The offline script is a separate, smaller experiment that fits scaling on training rows only. Its dependencies are listed in [requirements.txt](requirements.txt).
