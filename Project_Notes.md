# IFRS 9 and CECL Expected Credit Loss Model

## What it is
An end-to-end expected credit loss demonstration using entirely synthetic data. No real borrower or lender data is used. Fixed seed: 20261220. The synthetic history contains 24,000 observations and the separate reporting book contains 4,000 accounts.

## Tech / skills
Python, numpy, pandas, scipy, scikit-learn, matplotlib; logistic regression, regularized regression, held-out validation, credit conversion factors, survival probabilities, discounted expected loss, staging, scenario weighting and model limitations. No dependencies added.

## Scope / role
Built the data generator, estimation pipeline, allowance engine, verification tests and reports. PD uses score, debt-to-income, utilization and log income. LGD and CCF regressions use observed synthetic default workouts only. No outcome variables enter prediction features. The stratified split has 18,000 training and 6,000 test observations, with 1,796 and 599 defaults respectively. The reporting book is generated independently, with synthetic score deterioration.

## Impact / metrics
These are synthetic demonstration results, not investment or business impact.

- Held-out PD ROC AUC: 0.812547; Brier score: 0.074863.
- Test predicted mean PD: 10.167274%; observed default rate: 9.983333%.
- Held-out default-only LGD MAE: 0.081697; CCF MAE: 0.097362; EAD MAE: $1,319.85.
- Reporting drawn balance: $67,268,331.58.
- Weighted IFRS allowance: $8,466,428.86; coverage against drawn balance: 12.586054%.
- Weighted CECL lifetime proxy allowance: $10,415,984.05.
- Weighted short-horizon allowance across the book: $7,822,173.36.
- Scenario overlay relative to base IFRS allowance: $693,374.65.

| Stage | Accounts | Drawn balance USD | Weighted IFRS allowance USD |
| --- | ---: | ---: | ---: |
| 1 | 3,076 | 51,590,998.55 | 4,634,266.88 |
| 2 | 807 | 13,599,297.81 | 2,601,280.79 |
| 3 | 117 | 2,078,035.23 | 1,230,881.19 |

## Modeling assumptions and limitations
The annual PD converts to a monthly conditional default probability. Monthly marginal default mass multiplies prior survival, LGD, projected EAD and a discount factor using the account effective-rate proxy. Short-horizon ECL includes lifetime workout losses associated with defaults in the next twelve months, capped at remaining maturity. Lifetime ECL uses every remaining month.

Stage assignment gives priority to default delinquency, then a delinquency backstop or a material relative and absolute PD increase. Defaulted accounts use drawn balance times discounted workout LGD, with undrawn commitments cancelled. This is a simplified cash-shortfall proxy without a separate recovery schedule. See source for the explicit staging thresholds and scenario parameters.

EAD equals drawn balance plus predicted CCF times undrawn commitment. Both components run off linearly over remaining contractual maturity; this is a stylized closed-end facility assumption, not a validated revolving-credit behavioral life model. Prepayment, modifications, cure, collateral segmentation, purchased credit-deteriorated assets and interest accrual details are excluded.

Upside, base and downside shocks shift PD log odds, LGD and CCF together. Shocks hold during the explicit forecast window then revert linearly. Weights, sensitivities and reversion are assumed, not estimated from macroeconomic history. Initial score deterioration is embedded before the scenario overlay; the scenarios represent incremental forward conditions. Staging stays fixed across scenarios.

CECL is a lifetime expected-loss proxy using the same scenarios and discounting convention, without jurisdiction-specific elections or detailed accounting treatment. Synthetic holdout accuracy measures recovery of the chosen simulation mechanism; it cannot establish generalization to real credit portfolios. Workout estimation assumes fully resolved outcomes and excludes censoring and recovery timing uncertainty. No external standard interpretation or accounting compliance claim is made.

## Status
Complete and verified locally.

Run date: 2026-12-20. Exact commands from the project directory:

```sh
python3 src/ecl_model.py
python3 -m unittest discover -s tests -v
```

Outputs: synthetic history and reporting book, loan/scenario loss details, stage and scenario summaries, JSON metrics and allowance chart. The test log is retained in `outputs/test_log.txt`. Notes can be regenerated with `python3 src/write_notes.py` after running the model.
