from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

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

trees = {
    "Gini": model(DecisionTreeClassifier(max_depth=3, criterion="gini", min_samples_leaf=10, random_state=seed)),
    "Entropy": model(DecisionTreeClassifier(max_depth=3, criterion="entropy", min_samples_leaf=10, random_state=seed)),
    "Deep": model(DecisionTreeClassifier(max_depth=None, criterion="gini", min_samples_leaf=10, random_state=seed)),
}

tree_matrices = {}
for key, pipe in trees.items():
    pipe.fit(a, u)
    pred = pipe.predict(b)
    tree_matrices[key] = confusion_matrix(v, pred)
    report = classification_report(v, pred, output_dict=True)
    print(key, classification_report(v, pred, digits=4))
    pd.DataFrame(report).T.to_csv(out / f"{key}.csv")
    if key == "Deep":
        clf = pipe[-1]
        print("Depth", clf.get_depth(), "Leaves", clf.get_n_leaves())

dt = trees["Gini"]
names = dt[0].get_feature_names_out()
print(names, dt[0].transform(a).shape)
print(export_text(dt[-1], feature_names=list(names)))

fig, ax = plt.subplots(figsize=(19, 8))
plot_tree(
    dt[-1], ax=ax, feature_names=list(names),
    class_names=["Остался", "Ушёл"], filled=True,
    rounded=True, fontsize=13, impurity=False
)
plt.savefig(out / "tree.png", dpi=210, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
for ax, (key, matrix) in zip(axes, tree_matrices.items()):
    ConfusionMatrixDisplay(matrix, display_labels=["Нет", "Да"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set(title=key, xlabel="Прогноз ухода", ylabel="Факт ухода")
plt.savefig(out / "tree_errors.png", dpi=210, bbox_inches="tight")
plt.close()