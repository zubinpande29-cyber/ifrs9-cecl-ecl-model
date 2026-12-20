# Synthetic IFRS 9 and CECL Expected Credit Loss Model

An end-to-end expected credit loss pipeline (PD, LGD, credit conversion, staging, scenario weighting) that produces IFRS 9 and CECL-style loss allowances for a synthetic loan book.

**Data:** ALL SYNTHETIC. A fixed-seed simulation generates 24,000 historical loans and a separate 4,000-loan reporting book. No real borrower, lender or market data is used, and there is no network access.

## Results

From `outputs/results.json` (USD, synthetic):

| Metric | Value |
|---|---:|
| Held-out PD ROC AUC | 0.8125 |
| Held-out PD Brier score | 0.0749 |
| Mean predicted PD vs observed default rate (test) | 10.17% vs 9.98% |
| Reporting book drawn balance | 67,268,332 |
| Weighted IFRS 9 allowance (coverage) | 8,466,429 (12.59%) |
| Weighted CECL lifetime-loss proxy | 10,415,984 |
| IFRS 9 allowance by scenario: upside / base / downside | 6,349,518 / 7,773,054 / 12,663,464 |
| Staging: stage 1 / 2 / 3 loans | 3,076 / 807 / 117 |

![ECL summary chart](outputs/ecl_summary.png)

## How to run

Needs Python with numpy, pandas, scipy, scikit-learn and matplotlib. From this directory:

```sh
python3 src/ecl_model.py
python3 -m unittest discover -s tests -v
```

## Limits

- Educational accounting proxy, not a regulatory implementation, and no claim of externally validated IFRS 9 or CECL compliance.
- Holdout accuracy only shows the model recovers the simulation's own mechanism; it is not evidence of predictive performance on real portfolios.
- Scenario weights and shock sensitivities are assumptions, not estimated from macroeconomic history.
- Simplified run-off, no prepayment, modifications, cures, collateral segmentation or purchased credit-impaired assets.

## Details

A self-contained credit risk portfolio project using entirely synthetic data with a fixed seed. No downloaded data, lender data, or network access is used.

Run from this directory:

```sh
python3 src/ecl_model.py
python3 -m unittest discover -s tests -v
```

Uses the installed Python, numpy, pandas, scipy, scikit-learn, and matplotlib packages. No additional dependencies were installed. Exact executed versions are saved in `outputs/results.json`.

The pipeline generates historical observations, fits logistic PD and ridge LGD/credit conversion models, scores a separate reporting book, assigns stages, and sums discounted monthly marginal default losses across weighted macro scenarios. CECL is represented by lifetime losses for the whole book. IFRS uses short-horizon default losses for performing accounts without significant risk increase and lifetime losses otherwise.

Read `Project_Notes.md` for results, assumptions, and limitations. Outputs include synthetic input CSVs, loan and scenario level loss calculations, stage and scenario summaries, JSON metrics, and a chart. Monetary amounts are USD; rates are fractions. `lgd_observed` and `ccf_observed` are blank for historical accounts without an observed default. The reporting book has no outcome labels.

The model is an educational accounting proxy. It is not a regulatory implementation or empirical evidence of real-world predictive performance. Scenario weights and shock sensitivities are specified assumptions. There is no claim of externally validated IFRS or CECL compliance.
