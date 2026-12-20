"""Synthetic credit loss demonstration. No external data or services."""
from pathlib import Path
import json
import platform
import os
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error
import sklearn
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1]/'outputs'/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['score', 'dti', 'utilization', 'income_log']
SEED = 20261220
SCENARIOS = {'upside': (0.2, -0.6), 'base': (0.6, 0.0), 'downside': (0.2, 1.5)}


def synthetic(n, rng):
    d = pd.DataFrame({'score': np.clip(rng.normal(665, 65, n), 420, 850),
                      'dti': rng.beta(3, 6, n),
                      'utilization': rng.uniform(.1, .95, n),
                      'income_log': rng.normal(11, .45, n)})
    d['limit'] = rng.uniform(5000, 60000, n)
    d['balance'] = d.limit * d.utilization
    d['annual_rate'] = rng.uniform(.06, .22, n)
    d['remaining_months'] = rng.integers(6, 61, n)
    return d


def generate_history(n=24000, seed=SEED):
    rng = np.random.default_rng(seed)
    d = synthetic(n, rng)
    true_pd = expit(-2.8 - .018*(d.score-660) + 2.5*(d.dti-.3)
                    + 1.2*(d.utilization-.5) - .35*(d.income_log-11))
    d['default'] = rng.binomial(1, true_pd)
    # These outcomes are observed only for defaults. LGD is already discounted
    # to the default date and includes stylized workout costs.
    default = d.default.eq(1)
    d['lgd_observed'] = np.nan
    d['ccf_observed'] = np.nan
    d.loc[default, 'lgd_observed'] = np.clip(.40 + .25*d.loc[default, 'dti']
        + .15*d.loc[default, 'utilization'] + rng.normal(0, .10, default.sum()), .02, .98)
    d.loc[default, 'ccf_observed'] = np.clip(.25 + .40*d.loc[default, 'utilization']
        + .15*d.loc[default, 'dti'] + rng.normal(0, .12, default.sum()), 0, 1)
    return d


def fit_models(history):
    train, test = train_test_split(history, test_size=.25, random_state=SEED,
                                   stratify=history.default)
    pd_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pd_model.fit(train[FEATURES], train.default)
    p = pd_model.predict_proba(test[FEATURES])[:, 1]
    models = {'pd': pd_model}
    metrics = {'history_loans': len(history), 'train_loans': len(train),
               'test_loans': len(test), 'train_defaults': int(train.default.sum()),
               'test_defaults': int(test.default.sum()),
               'pd_test_auc': roc_auc_score(test.default, p),
               'pd_test_brier': brier_score_loss(test.default, p),
               'pd_test_predicted_mean': float(p.mean()),
               'pd_test_observed_rate': float(test.default.mean())}
    for key, target in [('lgd', 'lgd_observed'), ('ccf', 'ccf_observed')]:
        tr, te = train[train.default.eq(1)], test[test.default.eq(1)]
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(tr[FEATURES], tr[target])
        pred = np.clip(model.predict(te[FEATURES]), 0, 1)
        models[key] = model
        metrics[key+'_test_mae'] = mean_absolute_error(te[target], pred)
        if key == 'ccf':
            metrics['ead_test_mae_usd'] = mean_absolute_error(
                te.balance + te[target]*(te.limit-te.balance),
                te.balance + pred*(te.limit-te.balance))
    return models, metrics


def stage_loans(d):
    # SICR policy is a demonstration assumption, not a regulatory threshold.
    return np.select([d.dpd >= 90, (d.dpd >= 30) | ((d.pd_current/d.pd_origination >= 2)
                     & (d.pd_current-d.pd_origination >= .02))], [3, 2], default=1)


def make_book(models, n=4000):
    rng = np.random.default_rng(SEED+1)
    d = synthetic(n, rng)
    d.insert(0, 'loan_id', np.arange(1, n+1))
    d['score_origination'] = d.score
    d['pd_origination'] = models['pd'].predict_proba(d[FEATURES])[:, 1]
    d['score'] = np.clip(d.score - rng.choice([0, 40, 100], n, p=[.65,.25,.1]), 350,850)
    d['pd_current'] = models['pd'].predict_proba(d[FEATURES])[:, 1]
    d['dpd'] = rng.choice([0, 15, 45, 95], n, p=[.81,.09,.07,.03])
    d['stage'] = stage_loans(d)
    d['lgd'] = np.clip(models['lgd'].predict(d[FEATURES]), .01, .99)
    d['ccf'] = np.clip(models['ccf'].predict(d[FEATURES]), 0, 1)
    d['ead_current'] = d.balance + d.ccf*(d.limit-d.balance)
    return d


def loss_curve(annual_pd, lgd, ead, annual_rate, months):
    """Marginal defaults include survival; PD is conditional annual hazard input.

    EAD at start of month declines linearly to contractual maturity. A default
    within the first year includes its full LGD at default, even if workout is later.
    """
    t = np.arange(1, months+1)
    pd_array = np.broadcast_to(np.asarray(annual_pd), (months,))
    q = -np.expm1(np.log1p(-np.clip(pd_array, 0, 1-1e-12))/12)
    survival = np.concatenate(([1.0], np.cumprod(1-q)[:-1]))
    marginal = survival*q
    exposure = ead * (months-t+1)/months
    loss = marginal * lgd * exposure / (1+annual_rate)**(t/12)
    return marginal, loss


def calculate(book):
    records = []
    for name, (weight, shock) in SCENARIOS.items():
        for r in book.itertuples(index=False):
            t = np.arange(1, r.remaining_months+1)
            # Macro shock fades after the explicit forecast window.
            path = shock*np.where(t <= 24, 1., np.maximum(0., (60-t)/36))
            p = expit(logit(r.pd_current)+.45*path)
            lgd = np.clip(r.lgd+.04*path, 0, 1)
            ccf = np.clip(r.ccf+.05*path, 0, 1)
            ead = r.balance + ccf*(r.limit-r.balance)
            _, loss = loss_curve(p, lgd, ead, r.annual_rate, r.remaining_months)
            if r.stage == 3:
                # Default has already occurred; undrawn commitments cancelled.
                # Discounted LGD estimates workout loss at the reporting date.
                short = lifetime = r.balance*float(lgd[0])
            else:
                short, lifetime = loss[:12].sum(), loss.sum()
            records.append((r.loan_id, r.stage, name, weight, short, lifetime,
                            short if r.stage == 1 else lifetime))
    return pd.DataFrame(records, columns=['loan_id','stage','scenario','weight',
                        'ecl_12m','ecl_lifetime','ifrs_ecl'])


def main():
    out = ROOT/'outputs'
    out.mkdir(exist_ok=True)
    history = generate_history()
    models, metrics = fit_models(history)
    book = make_book(models)
    detail = calculate(book)
    for name in ['ecl_12m','ecl_lifetime','ifrs_ecl']:
        detail['weighted_'+name] = detail[name]*detail.weight
    stage = detail.groupby('stage')[['weighted_ecl_12m','weighted_ecl_lifetime','weighted_ifrs_ecl']].sum()
    stage = book.groupby('stage').agg(loans=('loan_id','size'), balance=('balance','sum')).join(stage)
    scenarios = detail.groupby('scenario')[['ecl_12m','ecl_lifetime','ifrs_ecl']].sum()
    metrics.update({'seed': SEED, 'book_loans': len(book), 'book_balance_usd': float(book.balance.sum()),
        'ifrs_ecl_usd': float(detail.weighted_ifrs_ecl.sum()),
        'cecl_lifetime_ecl_usd': float(detail.weighted_ecl_lifetime.sum()),
        'all_book_12m_ecl_usd': float(detail.weighted_ecl_12m.sum()),
        'ifrs_coverage_ratio': float(detail.weighted_ifrs_ecl.sum()/book.balance.sum()),
        'macro_overlay_vs_base_usd': float(detail.weighted_ifrs_ecl.sum()-scenarios.loc['base','ifrs_ecl']),
        'stages': json.loads(stage.to_json(orient='index')),
        'scenarios': json.loads(scenarios.to_json(orient='index'))})
    versions = {'python': platform.python_version(), 'numpy': np.__version__,
                'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
                'scipy': __import__('scipy').__version__, 'matplotlib': matplotlib.__version__}
    metrics['versions'] = versions
    history.to_csv(out/'synthetic_history.csv', index=False)
    book.to_csv(out/'synthetic_loan_book.csv', index=False)
    detail.to_csv(out/'loan_scenario_ecl.csv', index=False)
    stage.to_csv(out/'stage_summary.csv')
    scenarios.to_csv(out/'scenario_summary.csv')
    (out/'results.json').write_text(json.dumps(metrics, indent=2)+'\n')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    stage[['weighted_ifrs_ecl','weighted_ecl_lifetime']].div(1e6).plot.bar(ax=axes[0])
    axes[0].set(ylabel='Synthetic allowance (USD millions)', title='Allowance by stage')
    axes[0].legend(['IFRS staging proxy','CECL lifetime proxy'])
    scenarios[['ifrs_ecl','ecl_lifetime']].reindex(['upside','base','downside']).div(1e6).plot.bar(ax=axes[1])
    axes[1].set(ylabel='Synthetic allowance (USD millions)',title='Macro scenarios')
    axes[1].legend(['IFRS staging proxy','CECL lifetime proxy'])
    fig.tight_layout()
    fig.savefig(out/'ecl_summary.png', dpi=160)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
