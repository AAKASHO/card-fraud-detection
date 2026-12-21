# How this project works (for interviews)

1. **Make data** (`make_data`): each row is a transaction. A hidden `fraud` flag is drawn first (0.4%), then features are drawn from different distributions for fraud and normal rows, so the model has real signal to learn.
2. **Split**: `train_test_split(..., stratify=y)` keeps the 0.4% fraud rate in both train and test. Without stratify, the test set could have very few frauds.
3. **No leakage**: `StandardScaler` is inside a `Pipeline`, so it is fitted only on training data. Fitting it on all data first would leak test statistics into training.
4. **Imbalance**: `class_weight="balanced"` makes a missed fraud cost more during training.
5. **Metrics**: accuracy is useless here (always predicting "not fraud" is 99.6% accurate). Precision = of flagged transactions, how many are fraud. Recall = of all frauds, how many we caught. PR-AUC summarises the trade-off across all thresholds.
6. **Threshold**: the model outputs probabilities. We pick the threshold with the best recall while precision stays at or above 0.80, because in practice a bank decides how many false alarms it can review.
7. **Explainability**: permutation importance shuffles one feature on the test set and measures how much PR-AUC drops. A big drop means the model relies on that feature. The noise feature should score about zero, and it does.

## Questions you may be asked
- *Why not accuracy?* Imbalance; see point 5.
- *Why did boosting do worse than logistic regression?* Near-linear synthetic signal, few positives, and default early stopping hurt it; see README.
- *What would you do with real data?* Time-based split instead of random, calibrate probabilities, cost-based threshold, monitor drift.
