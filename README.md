# Synthetic IFRS 9 and CECL Expected Credit Loss Model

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
