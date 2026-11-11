"""Search for composite / interaction features that may approximate the
generative rule of the target."""
import itertools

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


def mat(cols):
    return tr[cols].to_numpy(float)


bal = mat([f'm{i}_daily_avg_bal' for i in range(1, 7)])
dep = mat([f'm{i}_deposit_total_value' for i in range(1, 7)])
wd = mat([f'm{i}_withdraw_total_value' for i in range(1, 7)])
rec = mat([f'm{i}_received_total_value' for i in range(1, 7)])
tfb = mat([f'm{i}_transfer_from_bank_total_value' for i in range(1, 7)])
pb = mat([f'm{i}_paybill_total_value' for i in range(1, 7)])
ms = mat([f'm{i}_mm_send_total_value' for i in range(1, 7)])
mp = mat([f'm{i}_merchantpay_total_value' for i in range(1, 7)])
inflow = rec + dep + tfb
outflow = wd + pb + ms + mp
net = inflow - outflow

E = 1.0
bal_r3, bal_o3 = bal[:, :3].mean(1), bal[:, 3:].mean(1)
inf_r3, inf_o3 = inflow[:, :3].mean(1), inflow[:, 3:].mean(1)
out_r3, out_o3 = outflow[:, :3].mean(1), outflow[:, 3:].mean(1)
net_r3, net_o3 = net[:, :3].mean(1), net[:, 3:].mean(1)
dep_r3, dep_o3 = dep[:, :3].mean(1), dep[:, 3:].mean(1)
wd_r3, wd_o3 = wd[:, :3].mean(1), wd[:, 3:].mean(1)

R = {
    'bal_ratio': (bal_r3 + E) / (bal_o3 + E),
    'bal_diff': bal_r3 - bal_o3,
    'inf_out_r3': (inf_r3 + E) / (out_r3 + E),
    'net_over_bal_r3': (net_r3 + E) / (bal_r3 + E),
    'dep_over_wd_r3': (dep_r3 + E) / (wd_r3 + E),
    'inf_ratio_w': (inf_r3 + E) / (inf_o3 + E),
    'net_ratio': (net_r3 + E) / (net_o3 + E),
    'dep_ratio': (dep_r3 + E) / (dep_o3 + E),
    'wd_ratio': (wd_r3 + E) / (wd_o3 + E),
    'bal_over_arpu': (bal_r3 + E) / (tr['arpu'].to_numpy() + E),
    'dep_over_arpu': (dep_r3 + E) / (tr['arpu'].to_numpy() + E),
    'net_over_arpu': (net_r3 + E) / (tr['arpu'].to_numpy() + E),
}

print('== individual bases ==')
for k, v in R.items():
    print(f'  {k:18s} auc={auc(v):.4f}')

print('\n== products of pairs ==')
res = []
for (ka, va), (kb, vb) in itertools.combinations(R.items(), 2):
    for name, prod in [('prod', va * vb), ('min', np.minimum(va, vb)), ('ratio', va / np.where(np.abs(vb) < 1e-9, np.nan, vb))]:
        a = auc(prod)
        res.append((a, f'{ka} {name} {kb}'))
for a, n in sorted(res, reverse=True)[:15]:
    print(f'  {n:46s} auc={a:.4f}')

print('\n== segment-conditional AUC of bal_ratio ==')
for seg in sorted(tr['segment'].unique()):
    m = (tr['segment'] == seg).to_numpy()
    print(f'  {seg:6s} n={m.sum():6d} auc={auc(R["bal_ratio"][m]):.4f} '
          f'(bal_diff {auc(R["bal_diff"][m]):.4f})')

print('\n== bal_ratio by target quantile detail ==')
q = pd.qcut(pd.Series(R['bal_ratio']), 10, labels=False, duplicates='drop')
print(pd.crosstab(q, y, normalize='index').round(3).to_string())

print('\n== threshold indicators ==')
for t in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.3]:
    ind = (R['bal_ratio'] < t).astype(int)
    print(f'  bal_ratio < {t:4.1f}: rate={y[ind == 1].mean():.3f} (n={int(ind.sum())}), '
          f'rate_other={y[ind == 0].mean():.3f}')
