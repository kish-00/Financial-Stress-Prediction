"""Systematic search over window-split / ratio hypotheses to characterise the
signal-generating structure of the dataset."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

tr = pd.read_csv('Data/Train.csv')
y = tr['liquidity_stress_next_30d']
CATS = ['paybill', 'merchantpay', 'transfer_from_bank', 'mm_send', 'received', 'deposit', 'withdraw']


def auc(v):
    v = pd.Series(np.asarray(v, dtype=float))
    v = v.replace([np.inf, -np.inf], np.nan).fillna(v.median())
    if v.nunique() < 2:
        return 0.5
    a = roc_auc_score(y, v)
    return max(a, 1 - a)


def m(cat, metric='total_value'):
    if cat == 'bal':
        cols = [f'm{i}_daily_avg_bal' for i in range(1, 7)]
    elif cat == 'total_volume':
        cols = [f'm{i}_{c}_volume' for i in range(1, 7) for c in CATS]
    elif cat == 'total_value':
        cols = [f'm{i}_{c}_total_value' for i in range(1, 7) for c in CATS]
    else:
        cols = [f'm{i}_{cat}_{metric}' for i in range(1, 7)]
    return tr[cols].to_numpy(float)


bal = m('bal')
dep = m('deposit')
wd = m('withdraw')
rec = m('received')
tfb = m('transfer_from_bank')
ms = m('mm_send')
pb = m('paybill')
mp = m('merchantpay')
tot = m('total_value')
tvol = m('total_volume')
inflow = rec + dep + tfb
outflow = wd + pb + ms + mp

print('== window split search: mean(rK) - mean(oK) ==')
series = {'bal': bal, 'dep': dep, 'wd': wd, 'rec': rec, 'tfb': tfb, 'ms': ms,
          'pb': pb, 'mp': mp, 'total_value': tot, 'total_volume': tvol,
          'inflow': inflow, 'outflow': outflow, 'net': inflow - outflow}
for name, arr in series.items():
    best = []
    for k in (1, 2, 3, 4):
        r = arr[:, :k].mean(1)
        o = arr[:, k:].mean(1)
        best.append(f'k{k} diff={auc(r - o):.3f} ratio={auc(r / np.maximum(o, 1)):.3f}')
    print(f'  {name:13s}', ' | '.join(best))

print('\n== single month vs rest ==')
for name, arr in series.items():
    a = [f'M{m}={auc(arr[:, m - 1]):.3f}' for m in range(1, 7)]
    print(f'  {name:13s}', ' '.join(a))

print('\n== recent-window ratio families (k=3) ==')
cands = {
    'dep_r3/wd_r3': dep[:, :3].sum(1) / np.maximum(wd[:, :3].sum(1), 1),
    'inflow_r3/outflow_r3': inflow[:, :3].sum(1) / np.maximum(outflow[:, :3].sum(1), 1),
    'net_r3': inflow[:, :3].sum(1) - outflow[:, :3].sum(1),
    'net_r3_minus_o3': (inflow[:, :3].sum(1) - outflow[:, :3].sum(1))
    - (inflow[:, 3:].sum(1) - outflow[:, 3:].sum(1)),
    'net_r3/bal_r3': (inflow[:, :3].sum(1) - outflow[:, :3].sum(1))
    / np.maximum(bal[:, :3].mean(1), 1),
    'bal_r3_minus_o3': bal[:, :3].mean(1) - bal[:, 3:].mean(1),
    'bal_r3_over_o3': bal[:, :3].mean(1) / np.maximum(bal[:, 3:].mean(1), 1),
    'bal_min_r3_minus_o3': bal[:, :3].min(1) - bal[:, 3:].min(1),
    'runway_months_r3': bal[:, :3].mean(1) / np.maximum(outflow[:, :3].mean(1) / 3, 1),
    'runway_months_o3': bal[:, 3:].mean(1) / np.maximum(outflow[:, 3:].mean(1) / 3, 1),
    'dep_r3/arpu': dep[:, :3].sum(1) / np.maximum(tr['arpu'], 1),
    'wd_r3/arpu': wd[:, :3].sum(1) / np.maximum(tr['arpu'], 1),
    'dep_minus_wd_r3': dep[:, :3].sum(1) - wd[:, :3].sum(1),
    'bal_r3_minus_dep_r3': bal[:, :3].mean(1) - dep[:, :3].mean(1),
    'bal_m1_minus_bal_m4': bal[:, 0] - bal[:, 3],
    'bal_r3_minus_o3_pct': (bal[:, :3].mean(1) - bal[:, 3:].mean(1))
    / np.maximum(np.abs(bal[:, 3:].mean(1)), 1),
}
for k, v in sorted(cands.items(), key=lambda kv: -auc(kv[1])):
    print(f'  {k:26s} auc={auc(v):.4f}')

print('\n== does balance-drop interact with segment? ==')
tr['bdrop'] = bal[:, :3].mean(1) - bal[:, 3:].mean(1)
tr['bq'] = pd.qcut(tr['bdrop'], 4, labels=False, duplicates='drop')
print(pd.crosstab([tr['segment'], tr['bq']], y, normalize='index').round(3).to_string())
