"""Card fraud detection on a synthetic, highly imbalanced dataset.
Compares logistic regression with gradient boosting, evaluated with PR-AUC, precision and recall."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, classification_report)
from sklearn.inspection import permutation_importance

def make_data(n=200_000, seed=11):
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < 0.004                       # ~0.4% fraud
    df = pd.DataFrame({
        "amount": np.where(fraud, rng.lognormal(6.6, 1.1, n), rng.lognormal(5.6, 1.0, n)),
        "hour": np.where(fraud, rng.choice(24, n, p=_p([0,1,2,3,4,23], .55)), rng.choice(24, n, p=_p(range(8, 22), .9))),
        "new_device": (rng.random(n) < np.where(fraud, .55, .07)).astype(int),
        "km_from_home": np.where(fraud, rng.exponential(120, n), rng.exponential(12, n)),
        "txns_last_hour": rng.poisson(np.where(fraud, 3.0, 0.5)),
        "merchant_risk": np.clip(rng.normal(np.where(fraud, .6, .3), .2, n), 0, 1),
        "card_age_days": rng.integers(5, 2500, n),      # pure noise feature
    })
    df["is_fraud"] = fraud.astype(int)
    return df

def _p(hours, mass):
    p = np.full(24, (1 - mass) / (24 - len(list(hours)))); p[list(hours)] = mass / len(list(hours)); return p / p.sum()

df = make_data()
X, y = df.drop(columns="is_fraud"), df["is_fraud"]
# Stratified split; scaling lives inside the pipeline so test data never leaks into the fit.
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print(f"rows={len(df)}  fraud rate={y.mean():.3%}  train={len(Xtr)} test={len(Xte)}")

models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, early_stopping=False, random_state=0),
}
fig, ax = plt.subplots(figsize=(6, 5)); scores = {}
for name, m in models.items():
    m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
    pr, rc, th = precision_recall_curve(yte, p)
    # operating point: highest recall with precision >= 0.80
    ok = np.where(pr[:-1] >= 0.80)[0]; t = th[ok[np.argmax(rc[:-1][ok])]] if len(ok) else 0.5
    pred = (p >= t).astype(int)
    scores[name] = dict(pr_auc=average_precision_score(yte, p), roc_auc=roc_auc_score(yte, p),
                        threshold=float(t), precision=precision_score(yte, pred), recall=recall_score(yte, pred))
    ax.plot(rc, pr, label=f"{name} (PR-AUC {scores[name]['pr_auc']:.3f})")
ax.axhline(yte.mean(), ls="--", c="gray", label="no-skill baseline")
ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)"); ax.legend(); fig.tight_layout()
fig.savefig("pr_curve.png", dpi=130)
print(pd.DataFrame(scores).T.round(3).to_string())

best = models["gradient_boosting"]
imp = permutation_importance(best, Xte, yte, scoring="average_precision", n_repeats=5, random_state=0, n_jobs=2)
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
print("\nPermutation importance (drop in PR-AUC):\n", imp.round(4).to_string())
fig, ax = plt.subplots(figsize=(6, 4)); imp.plot.barh(ax=ax); ax.set_title("Feature importance (gradient boosting)")
fig.tight_layout(); fig.savefig("feature_importance.png", dpi=130)
