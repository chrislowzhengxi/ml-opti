"""15.095 HW5, Question 3: Multimodal Prediction with Missing Modalities."""
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

TAB = ["age", "heart_rate", "resp_rate", "spo2", "sbp", "temp",
       "wbc", "creatinine", "lactate", "gcs"]
NOTE = [f"note_{i}" for i in range(1, 17)]
IMG = [f"img_{i}" for i in range(1, 17)]
ALL = TAB + NOTE + IMG  # 42 features

y_tr, y_te = train["died"].values, test["died"].values
X_tr, X_te = train[ALL], test[ALL]

# Modality availability (a modality is either fully present or fully missing)
img_tr, img_te = X_tr[IMG].notna().all(axis=1), X_te[IMG].notna().all(axis=1)
note_tr, note_te = X_tr[NOTE].notna().all(axis=1), X_te[NOTE].notna().all(axis=1)


def fit_auc(Xtr, ytr, Xte, yte):
    model = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          random_state=15095)
    model.fit(Xtr, ytr)
    return roc_auc_score(yte, model.predict_proba(Xte)[:, 1])


results = []

# ---------------- (a) ----------------
# Tabular features only, all patients
auc = fit_auc(X_tr[TAB], y_tr, X_te[TAB], y_te)
results.append(("(a) Tabular only", auc, f"all test ({len(X_te)})"))

# Complete case: train and test only on patients with both X-ray and note
cc_tr, cc_te = img_tr & note_tr, img_te & note_te
auc = fit_auc(X_tr[cc_tr], y_tr[cc_tr], X_te[cc_te], y_te[cc_te])
results.append(("(a) Complete case, 42 features", auc,
                f"test with both ({cc_te.sum()})"))
print(f"Fraction of test patients the complete-case model can score: "
      f"{cc_te.mean():.3f} ({cc_te.sum()}/{len(X_te)})")

# ---------------- (b) ----------------
# (i) Mean imputation with training column means
means = X_tr.mean()
auc = fit_auc(X_tr.fillna(means), y_tr, X_te.fillna(means), y_te)
results.append(("(b-i) Mean imputation", auc, "all test"))

# (ii) Standardize with training mean/std, then 5-NN imputation fit on training
sd = X_tr.std()
Z_tr, Z_te = (X_tr - means) / sd, (X_te - means) / sd
knn = KNNImputer(n_neighbors=5).fit(Z_tr)
K_tr = pd.DataFrame(knn.transform(Z_tr), columns=ALL)
K_te = pd.DataFrame(knn.transform(Z_te), columns=ALL)
auc = fit_auc(K_tr, y_tr, K_te, y_te)
results.append(("(b-ii) 5-NN imputation", auc, "all test"))

# (iii) Same as (ii) plus missingness indicators
K_tr_ind = K_tr.assign(has_image=img_tr.astype(int).values,
                       has_note=note_tr.astype(int).values)
K_te_ind = K_te.assign(has_image=img_te.astype(int).values,
                       has_note=note_te.astype(int).values)
auc = fit_auc(K_tr_ind, y_tr, K_te_ind, y_te)
results.append(("(b-iii) 5-NN + indicators", auc, "all test"))

# (iv) No imputation: XGBoost handles NaN natively
auc = fit_auc(X_tr, y_tr, X_te, y_te)
results.append(("(b-iv) No imputation (NaN)", auc, "all test"))

print()
print(f"{'Model':34s} {'Test AUC':>8s}   Test population")
for name, auc, pop in results:
    print(f"{name:34s} {auc:8.3f}   {pop}")

# ---------------- (c) hint ----------------
# After mean imputation, every patient without an X-ray has the same img_1 value
same = (X_tr.fillna(means)["img_1"] == means["img_1"]).mean()
print(f"\nShare of training patients with img_1 equal to the mean value: {same:.3f}")
