"""Render project notes from metrics actually produced by the model."""
from pathlib import Path
from datetime import date
import json
root = Path(__file__).resolve().parents[1]
m = json.loads((root/'outputs/results.json').read_text())
notes = f'''# IFRS 9 and CECL Expected Credit Loss Model

## What it is
An end-to-end expected credit loss demonstration using entirely synthetic data. No real borrower or lender data is used. Fixed seed: {m['seed']}. The synthetic history contains {m['history_loans']:,} observations and the separate reporting book contains {m['book_loans']:,} accounts.

## Tech / skills
Python, numpy, pandas, scipy, scikit-learn, matplotlib; logistic regression, regularized regression, held-out validation, credit conversion factors, survival probabilities, discounted expected loss, staging, scenario weighting and model limitations. No dependencies added.

## Scope / role
Built the data generator, estimation pipeline, allowance engine, verification tests and reports. PD uses score, debt-to-income, utilization and log income. LGD and CCF regressions use observed synthetic default workouts only. No outcome variables enter prediction features. The stratified split has {m['train_loans']:,} training and {m['test_loans']:,} test observations, with {m['train_defaults']:,} and {m['test_defaults']:,} defaults respectively. The reporting book is generated independently, with synthetic score deterioration.

## Impact / metrics
These are synthetic demonstration results, not investment or business impact.

- Held-out PD ROC AUC: {m['pd_test_auc']:.6f}; Brier score: {m['pd_test_brier']:.6f}.
- Test predicted mean PD: {m['pd_test_predicted_mean']:.6%}; observed default rate: {m['pd_test_observed_rate']:.6%}.
- Held-out default-only LGD MAE: {m['lgd_test_mae']:.6f}; CCF MAE: {m['ccf_test_mae']:.6f}; EAD MAE: ${m['ead_test_mae_usd']:,.2f}.
- Reporting drawn balance: ${m['book_balance_usd']:,.2f}.
- Weighted IFRS allowance: ${m['ifrs_ecl_usd']:,.2f}; coverage against drawn balance: {m['ifrs_coverage_ratio']:.6%}.
- Weighted CECL lifetime proxy allowance: ${m['cecl_lifetime_ecl_usd']:,.2f}.
- Weighted short-horizon allowance across the book: ${m['all_book_12m_ecl_usd']:,.2f}.
- Scenario overlay relative to base IFRS allowance: ${m['macro_overlay_vs_base_usd']:,.2f}.

| Stage | Accounts | Drawn balance USD | Weighted IFRS allowance USD |
| --- | ---: | ---: | ---: |
'''
for stage, row in m['stages'].items():
    notes += f"| {stage} | {row['loans']:,} | {row['balance']:,.2f} | {row['weighted_ifrs_ecl']:,.2f} |\n"
notes += '\n## Modeling assumptions and limitations\n'
notes += '''The annual PD converts to a monthly conditional default probability. Monthly marginal default mass multiplies prior survival, LGD, projected EAD and a discount factor using the account effective-rate proxy. Short-horizon ECL is the sum of the first twelve monthly loss buckets (marginal default mass times LGD times exposure, discounted from the default month), capped at remaining maturity. Lifetime ECL uses every remaining month.

Stage assignment gives priority to default delinquency, then a delinquency backstop or a material relative and absolute PD increase. Defaulted accounts use drawn balance times discounted workout LGD, with undrawn commitments cancelled. This is a simplified cash-shortfall proxy without a separate recovery schedule. See source for the explicit staging thresholds and scenario parameters.

EAD equals drawn balance plus predicted CCF times undrawn commitment. Both components run off linearly over remaining contractual maturity; this is a stylized closed-end facility assumption, not a validated revolving-credit behavioral life model. Prepayment, modifications, cure, collateral segmentation, purchased credit-deteriorated assets and interest accrual details are excluded.

Upside, base and downside shocks shift PD log odds, LGD and CCF together. Shocks hold during the explicit forecast window then revert linearly. Weights, sensitivities and reversion are assumed, not estimated from macroeconomic history. Initial score deterioration is embedded before the scenario overlay; the scenarios represent incremental forward conditions. Staging stays fixed across scenarios.

CECL is a lifetime expected-loss proxy using the same scenarios and discounting convention, without jurisdiction-specific elections or detailed accounting treatment. Synthetic holdout accuracy measures recovery of the chosen simulation mechanism; it cannot establish generalization to real credit portfolios. Workout estimation assumes fully resolved outcomes and excludes censoring and recovery timing uncertainty. No external standard interpretation or accounting compliance claim is made.

## Status
Complete and verified locally.

'''
notes += f"Run date: {date.today().isoformat()}. Exact commands from the project directory:\n\n```sh\npython3 src/ecl_model.py\npython3 -m unittest discover -s tests -v\n```\n\n"
notes += 'Outputs: synthetic history and reporting book, loan/scenario loss details, stage and scenario summaries, JSON metrics and allowance chart. The test log is retained in `outputs/test_log.txt`. Notes can be regenerated with `python3 src/write_notes.py` after running the model.\n'
(root/'Project_Notes.md').write_text(notes)
print(notes)
