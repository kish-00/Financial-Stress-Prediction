"""
Blend v2.1: optimize combination of model OOFs for the best honest CV logloss.

Methods compared (all evaluated honestly on OOF):
  A. weighted average in probability space   (Dirichlet search + coord refine)
  B. weighted average in logit space         (same search)
  C. nested-CV logistic stacking on logits   (5-fold LR meta-learner)

Final prediction uses the best method; test preds blended identically.

Inputs (download/): cv_lgb_tuned.npz, cv_lgb_base.npz, cv_cat_f3.npz, cv_xgb_f3.npz
Outputs: download/submission_v2.csv, download/blend_metrics.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

OUT = "/home/z/my-project/download"
CLIP = 1e-7
SEED = 42


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return (pd.Series(z["oof"], index=z["train_ids"].astype(str)),
            pd.Series(z["pred_test"], index=z["test_ids"].astype(str)),
            pd.Series(z["y"].astype(int), index=z["train_ids"].astype(str)))


components = {}
for name, path in [
    ("lgb_tuned", f"{OUT}/cv_lgb_tuned.npz"),
    ("lgb_base",  f"{OUT}/cv_lgb_base.npz"),
    ("cat_f3",    f"{OUT}/cv_cat_f3.npz"),
    ("xgb_f3",    f"{OUT}/cv_xgb_f3.npz"),
]:
    o, p, y = load_npz(path)
    components[name] = (o, p)

y = y
ids = y.index
names = list(components)
oof_mat  = np.column_stack([components[k][0].reindex(ids).values for k in names])
test_mat = np.column_stack([components[k][1].reindex(sorted(components[names[0]][1].index)).values
                            for k in names])
test_ids = sorted(components[names[0]][1].index)
print("OOF matrix:", oof_mat.shape, " test matrix:", test_mat.shape, "| models:", names)

for j, k in enumerate(names):
    ll = log_loss(y.values, np.clip(oof_mat[:, j], CLIP, 1 - CLIP))
    auc = roc_auc_score(y.values, oof_mat[:, j])
    print(f"    [{k:<10s}] alone: ll={ll:.5f} auc={auc:.5f}")

yv = y.values
logit_oof  = np.log(np.clip(oof_mat, CLIP, 1 - CLIP) / (1 - np.clip(oof_mat, CLIP, 1 - CLIP)))
logit_test = np.log(np.clip(test_mat, CLIP, 1 - CLIP) / (1 - np.clip(test_mat, CLIP, 1 - CLIP)))


def search_weights(M, transform=None):
    """Dirichlet sampling + coordinate refinement on matrix M.
    If transform given, prediction = transform(M @ w) before logloss."""
    def eval_w(w):
        z = M @ w
        p = transform(z) if transform is not None else z
        return log_loss(yv, np.clip(p, CLIP, 1 - CLIP))

    rng = np.random.RandomState(SEED)
    n = M.shape[1]
    w0 = np.ones(n) / n
    best_ll = eval_w(w0)
    best_w = w0.copy()
    for _ in range(40000):
        w = rng.dirichlet(np.ones(n) * 0.6)
        ll = eval_w(w)
        if ll < best_ll:
            best_ll, best_w = ll, w
    for _ in range(6):
        for i in range(n):
            for delta in np.linspace(-0.05, 0.05, 41):
                w2 = best_w.copy()
                w2[i] = np.clip(w2[i] + delta, 0.0, 1.0)
                s = w2.sum()
                if s <= 0:
                    continue
                w2 /= s
                ll = eval_w(w2)
                if ll < best_ll:
                    best_ll, best_w = ll, w2
    return best_w / best_w.sum(), best_ll


sigmoid = lambda z: 1 / (1 + np.exp(-z))

print("\n[A] prob-space weight search ...")
w_prob, ll_prob = search_weights(oof_mat)

print("[B] logit-space weight search ...")
w_log, ll_logit = search_weights(logit_oof, transform=sigmoid)
logit_blend_oof = sigmoid(logit_oof @ w_log)

print("[C] nested-CV logistic stacking ...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
stack_oof = np.zeros(len(yv))
for tr, va in skf.split(logit_oof, yv):
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(logit_oof[tr], yv[tr])
    stack_oof[va] = lr.predict_proba(logit_oof[va])[:, 1]
ll_stack = log_loss(yv, np.clip(stack_oof, CLIP, 1 - CLIP))

print(f"\n    [A] prob-blend  : ll={ll_prob:.5f}  auc={roc_auc_score(yv, np.clip(oof_mat @ w_prob, CLIP, 1-CLIP)):.5f}")
print(f"    [B] logit-blend : ll={ll_logit:.5f}  auc={roc_auc_score(yv, logit_blend_oof):.5f}")
print(f"    [C] stack(nested): ll={ll_stack:.5f}  auc={roc_auc_score(yv, stack_oof):.5f}")

methods = {"A_prob_blend": (ll_prob, None), "B_logit_blend": (ll_logit, None), "C_nested_stack": (ll_stack, None)}
best_method = min(methods, key=lambda k: methods[k][0])
print(f"\n==> best method: {best_method} (ll={methods[best_method][0]:.5f})")

# ----------------------------------------------------------------------
# Build final test predictions with the best method
# ----------------------------------------------------------------------
if best_method == "A_prob_blend":
    final_test = np.clip(test_mat @ w_prob, CLIP, 1 - CLIP)
    final_oof  = np.clip(oof_mat @ w_prob, CLIP, 1 - CLIP)
    detail = {"weights": dict(zip(names, map(float, w_prob))), "space": "prob"}
elif best_method == "B_logit_blend":
    final_test = 1 / (1 + np.exp(-(logit_test @ w_log)))
    final_oof  = logit_blend_oof
    detail = {"weights_logit": dict(zip(names, map(float, w_log))), "space": "logit"}
else:
    lr_full = LogisticRegression(C=1.0, max_iter=2000)
    lr_full.fit(logit_oof, yv)
    final_test = lr_full.predict_proba(logit_test)[:, 1]
    final_oof  = stack_oof
    detail = {"coefs": dict(zip(names, map(float, lr_full.coef_[0]))),
              "intercept": float(lr_full.intercept_[0]), "space": "logit_stack"}

final_test = np.clip(final_test, CLIP, 1 - CLIP)
final_ll  = log_loss(yv, np.clip(final_oof, CLIP, 1 - CLIP))
final_auc = roc_auc_score(yv, final_oof)
print(f"\nFINAL: OOF logloss={final_ll:.5f}  auc={final_auc:.5f}")

sub = pd.DataFrame({"ID": test_ids, "Target": final_test})
sub.to_csv(f"{OUT}/submission_v2.csv", index=False)
print(f"Saved -> {OUT}/submission_v2.csv ({len(sub)} rows)")
print(sub.head())

with open(f"{OUT}/blend_metrics.json", "w") as f:
    json.dump({"method": best_method, "oof_logloss": float(final_ll),
               "oof_auc": float(final_auc),
               "candidates": {k: float(v[0]) for k, v in methods.items()},
               "detail": detail}, f, indent=2)
print("Saved -> download/blend_metrics.json")
