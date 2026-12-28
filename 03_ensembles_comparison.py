from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier

seed = 42
out = Path("results")

train_df = pd.read_parquet(out / "train_feat.parquet")
test_df = pd.read_parquet(out / "test_feat.parquet")

u = train_df["Churn"]
v = test_df["Churn"]
a = train_df.drop(columns=["Churn"])
b = test_df.drop(columns=["Churn"])

nums = ["tenure", "MonthlyCharges", "TotalCharges"]
cats = [c for c in a if c not in nums + ["NoBill", "Services"]]

def model(clf):
    prep = ColumnTransformer([
        ("num", StandardScaler(), nums + ["NoBill", "Services"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ], verbose_feature_names_out=False)
    return make_pipeline(prep, clf)

class ChurnBoost(XGBClassifier):
    def fit(self, X, y, **kwargs):
        self.set_params(scale_pos_weight=(y == 0).sum() / y.sum())
        return super().fit(X, y, **kwargs)

candidates = {
    "Gini": model(DecisionTreeClassifier(max_depth=3, criterion="gini", min_samples_leaf=10, random_state=seed)),
    "Entropy": model(DecisionTreeClassifier(max_depth=3, criterion="entropy", min_samples_leaf=10, random_state=seed)),
    "Deep": model(DecisionTreeClassifier(max_depth=None, criterion="gini", min_samples_leaf=10, random_state=seed)),
}
for n, depth in [(80, 7), (240, 7), (240, 12)]:
    candidates[f"RF-{n}-{depth}"] = model(RandomForestClassifier(
        n_estimators=n, max_depth=depth, min_samples_leaf=5,
        random_state=seed, oob_score=True, n_jobs=3
    ))
for n, depth in [(60, 2), (160, 2), (160, 4)]:
    candidates[f"XGB-{n}-{depth}"] = model(ChurnBoost(
        n_estimators=n, max_depth=depth, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.85, n_jobs=3,
        random_state=seed, tree_method="hist"
    ))
for n, c in [(15, 0.1), (45, 0.1), (45, 1.0)]:
    lr = LogisticRegression(C=c, max_iter=800, solver="liblinear")
    candidates[f"Bag-{n}-{c}"] = model(BaggingClassifier(
        estimator=lr, n_estimators=n, oob_score=(n >= 45), random_state=seed
    ))

scores = {}
for key, pipe in candidates.items():
    folds = cross_validate(
        pipe, a, u, cv=5, error_score="raise", scoring=["roc_auc", "f1", "recall"]
    )
    auc = folds["test_roc_auc"]
    scores[key] = [auc.mean(), auc.std(), folds["test_f1"].mean(), folds["test_recall"].mean()]
    print(key, scores[key], flush=True)

cv = pd.DataFrame.from_dict(scores, orient="index", columns=["AUC", "SD", "F1", "Recall"])
cv.to_csv(out / "cv.csv")

best = [cv.loc[cv.index.str.startswith(k), "AUC"].idxmax() for k in ("RF", "XGB", "Bag")]
winner = cv.loc[best, "AUC"].idxmax()
tree_key = cv.loc[best[:2], "AUC"].idxmax()
print("Winner:", winner, "| Best tree-based ensemble:", tree_key)

selected = ["Gini", "Entropy", "Deep"] + best
results, matrices = {}, {}
for key in selected:
    pipe = candidates[key].fit(a, u)
    clf = pipe[-1]
    prob = pipe.predict_proba(b)[:, 1]
    pred = (prob > 0.5).astype(int)
    matrices[key] = confusion_matrix(v, pred)
    tn, fp, fn, tp = matrices[key].ravel()
    report = classification_report(v, pred, output_dict=True)
    print(key, classification_report(v, pred, digits=4))
    pd.DataFrame(report).T.to_csv(out / f"{key}.csv")

    oob = getattr(clf, "oob_decision_function_", None)
    val = roc_auc_score(u, oob[:, 1]) if oob is not None else np.nan
    train_auc = roc_auc_score(u, pipe.predict_proba(a)[:, 1])
    results[key] = [
        val, cv.loc[key, "AUC"], train_auc, roc_auc_score(v, prob),
        report["accuracy"], report["1"]["precision"], report["1"]["recall"],
        report["1"]["f1-score"], np.sqrt((tp / (tp + fn)) * (tn / (tn + fp))),
        tn, fp, fn, tp
    ]
    if key == winner:
        k = round(0.2 * len(v))
        print("Top 20%", k, v.iloc[np.argsort(-prob)[:k]].sum())

cols = "OOB CV Train Test Acc Prec Recall F1 Gmean TN FP FN TP".split()
table = pd.DataFrame.from_dict(results, orient="index", columns=cols)
table.to_csv(out / "metrics.csv")
print(table.to_string())

teal = "#127D78"
plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False
})

fig, axes = plt.subplots(3, 2, figsize=(8, 9), layout="constrained")
for ax, (key, matrix) in zip(axes.flat, matrices.items()):
    ConfusionMatrixDisplay(matrix, display_labels=["Нет", "Да"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set(title=key, xlabel="Прогноз ухода", ylabel="Факт ухода")
plt.savefig(out / "errors.png", dpi=210, bbox_inches="tight")
plt.close()

pipe = candidates[tree_key]
names = pipe[0].get_feature_names_out()
importance = pd.Series(pipe[-1].feature_importances_, index=names)
top = importance.nlargest(15).sort_values()
print(top)
ax = top.plot.barh(figsize=(9, 5), color=teal)
ax.bar_label(ax.containers[0], fmt=" %.3f")
ax.set_xlim(0, top.max() * 1.2)
ax.set_xlabel("Относительная важность")
plt.savefig(out / "importance.png", dpi=210, bbox_inches="tight")
plt.close()

sample = pd.DataFrame(pipe[0].transform(b), columns=names)
values = shap.TreeExplainer(pipe[-1]).shap_values(sample)
if values.ndim == 3:
    values = values[:, :, 1]
sv = pd.DataFrame(values, columns=names)
print(sv.abs().mean().nlargest(10))
for c in sv.abs().mean().nlargest(6).index:
    print(c, sv[c].groupby(sample[c] > 0).mean())
shap.summary_plot(
    values, sample, max_display=15, show=False,
    rng=seed, plot_size=(9, 5.5), color_bar_label="Значение"
)
plt.xlabel("Вклад SHAP в оценку оттока")
plt.savefig(out / "shap.png", dpi=210, bbox_inches="tight")
plt.close()