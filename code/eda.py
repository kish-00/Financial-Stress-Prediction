"""Quick EDA: hypothesis-driven feature checks against the target."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

tr = pd.read_csv('Data/Train.csv')
y = tr['liquidity_stress_next_30d']
cats = ['paybill', 'merchantpay', 'transfer_from_bank', 'mm_send', 'received', 'deposit', 'withdraw']


def auc(v):
    v = pd.Series(np.asarray(v, dtype=float))
    v = v.fillna(v.median())
    if v.nunique() < 2:
        return 0.5
    a = roc_auc_score(y, v)
    return max(a, 1 - a)


def vals(prefix, metric, n=6):
    pat = f'm{{i}}_{prefix}' if metric is None else f'm{{i}}_{prefix}_{metric}'
    return tr[[pat.format(i=i) for i in range(1, n + 1)]].to_numpy(float)


print('== month-wise univariate AUC ==')
for cat, metric in [('daily_avg_bal', None), ('deposit', 'total_value'), ('received', 'total_value'),
                    ('withdraw', 'total_value'), ('mm_send', 'total_value'), ('paybill', 'total_value'),
                    ('merchantpay', 'total_value'), ('transfer_from_bank', 'total_value')]:
    row = []
    for m in range(1, 7):
        c = f'm{m}_daily_avg_bal' if metric is None else f'm{m}_{cat}_{metric}'
        if c in tr.columns:
            row.append(f'M{m}:{auc(tr[c]):.3f}')
    print(f'  {(cat or "balance"):22s}', ' '.join(row))

d = vals('deposit', 'total_value')
w = vals('withdraw', 'total_value')
r = vals('received', 'total_value')
b = vals('daily_avg_bal', None)
tfb = vals('transfer_from_bank', 'total_value')
mp = vals('merchantpay', 'total_value')
pb = vals('paybill', 'total_value')
ms = vals('mm_send', 'total_value')
bal = tr[[f'm{i}_daily_avg_bal' for i in range(1, 7)]].to_numpy(float)

print('\n== hypothesis feature AUCs ==')
cand = {
    'dep_r3_mean': d[:, :3].mean(1),
    'dep_o3_mean': d[:, 3:].mean(1),
    'dep_r3_minus_o3': d[:, :3].mean(1) - d[:, 3:].mean(1),
    'dep_r3_over_o3': d[:, :3].mean(1) / np.maximum(d[:, 3:].mean(1), 1),
    'wd_r3_minus_o3': w[:, :3].mean(1) - w[:, 3:].mean(1),
    'wd_r3_over_o3': w[:, :3].mean(1) / np.maximum(w[:, 3:].mean(1), 1),
    'rec_r3_minus_o3': r[:, :3].mean(1) - r[:, 3:].mean(1),
    'bal_r3_minus_o3': bal[:, :3].mean(1) - bal[:, 3:].mean(1),
    'bal_min': bal.min(1),
    'bal_minus_wd_r3': bal[:, :3].mean(1) - w[:, :3].mean(1),
    'net_r3': (r[:, :3] + d[:, :3]).sum(1) - w[:, :3].sum(1),
    'net_o3': (r[:, 3:] + d[:, 3:]).sum(1) - w[:, 3:].sum(1),
    'net_r3_minus_o3': (r[:, :3] + d[:, :3]).sum(1) - (r[:, 3:] + d[:, 3:]).sum(1)
    - (w[:, :3].sum(1) - w[:, 3:].sum(1)),
    'bal_cover_r3': bal[:, :3].mean(1) / np.maximum(w[:, :3].mean(1), 1),
    'dep_cover_r3': d[:, :3].sum(1) / np.maximum(w[:, :3].sum(1), 1),
    'tfb_r3_minus_o3': tfb[:, :3].mean(1) - tfb[:, 3:].mean(1),
    'pay_m1_minus_m3': pb[:, 0] - pb[:, 2],
    'mm_r3_minus_o3': ms[:, :3].mean(1) - ms[:, 3:].mean(1),
    'dep_zero_m1': (d[:, 0] == 0).astype(int),
    'wd_zero_m1': (w[:, 0] == 0).astype(int),
}
for k, v in sorted(cand.items(), key=lambda kv: -auc(kv[1])):
    print(f'  {k:22s} auc={auc(v):.4f}')

print('\n== target rate by segment x deposit trend quintile ==')
tr['dep_trend'] = d[:, :3].mean(1) - d[:, 3:].mean(1)
tr['q'] = pd.qcut(tr['dep_trend'], 5, labels=False, duplicates='drop')
ct = pd.crosstab(tr['q'], tr['liquidity_stress_next_30d'], normalize='index').round(3)
print(ct.to_string())

print('\n== target rate by segment x withdrawal trend quintile ==')
tr['wd_trend'] = w[:, :3].mean(1) - w[:, 3:].mean(1)
tr['qw'] = pd.qcut(tr['wd_trend'], 5, labels=False, duplicates='drop')
ct = pd.crosstab(tr['qw'], tr['liquidity_stress_next_30d'], normalize='index').round(3)
print(ct.to_string())

print('\n== balance quintile vs target ==')
tr['bq'] = pd.qcut(bal[:, 0], 5, labels=False, duplicates='drop')
print(pd.crosstab(tr['bq'], tr['liquidity_stress_next_30d'], normalize='index').round(3).to_string())
