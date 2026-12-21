# Card Fraud Detection (scikit-learn)

Binary classifier for fraudulent card transactions on a heavily imbalanced dataset (about 0.4% fraud). Compares a logistic regression baseline with gradient boosting, and evaluates with precision, recall and PR-AUC instead of accuracy.

> **Data note:** the data is **synthetic** (seeded, generated in `fraud.py`, 200,000 rows). Fraud patterns (far from home, new device, night hours, bursts of transactions, risky merchants) were built in deliberately; `card_age_days` is a pure-noise feature used as a sanity check. Results show the modelling approach works, not how it would perform on real card data.

## Run
```bash
pip install -r requirements.txt
python fraud.py      # trains both models, prints metrics, saves pr_curve.png and feature_importance.png
```

## Results (test set, 50,000 rows, about 200 fraud cases; see `results.txt`)
| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.903 | 0.996 | 0.80 | 0.86 |
| Gradient boosting | 0.843 | 0.987 | 0.80 | 0.83 |

Precision and recall are at the threshold giving the highest recall while keeping precision at or above 0.80.

- Accuracy would be about 99.6% for a model that flags nothing, which is why PR-AUC, precision and recall are used.
- Logistic regression wins here because the synthetic fraud signal is close to linear and only about 600 fraud cases are available for training, so boosting overfits. On real data with feature interactions the result could reverse.
- Gradient boosting scored lower (PR-AUC 0.735) with scikit-learn's default automatic early stopping, because its validation split held very few fraud cases. Turning early stopping off fixed it. This is documented in `LEARN.md`.
- Permutation importance ranks `km_from_home`, `txns_last_hour` and `merchant_risk` highest; the noise feature `card_age_days` sits at about zero.
