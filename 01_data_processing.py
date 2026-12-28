import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

seed = 42
out = Path("results")
out.mkdir(exist_ok=True)

file = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else file)
print(data.shape, data.dtypes, data.head().T, sep="\n")

assert data.customerID.is_unique
data.TotalCharges = pd.to_numeric(data.TotalCharges, errors="coerce")

miss = data.isna()
print(pd.DataFrame({"n": miss.sum(), "%": 100 * miss.mean()}))
print(data.loc[miss.TotalCharges, "tenure"].value_counts())

y = data.Churn.map({"Yes": 1, "No": 0})
print(y.value_counts(), y.mean(), y.mean() / (1 - y.mean()))

X = data.drop(columns=["Churn", "customerID"])
a, b, u, v = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=seed
)

nums = ["tenure", "MonthlyCharges", "TotalCharges"]
cats = [c for c in X if c not in nums]
print(a.shape, b.shape, u.sum(), v.sum())
print(a[nums].describe(), a.groupby(u)[nums].median())

for c in nums:
    q, r = a[c].quantile([0.25, 0.75])
    print(c, ((a[c] < q - 1.5 * (r - q)) | (a[c] > r + 1.5 * (r - q))).sum())
for c in cats:
    print(pd.crosstab(a[c], u))
print(pd.crosstab([a.Contract, a.tenure <= 12], u))

def features(frame):
    z = frame.copy()
    missing = z.TotalCharges.isna()
    assert z.loc[missing, "tenure"].eq(0).all()
    z["NoBill"] = missing.astype(int)
    z["TotalCharges"] = z.TotalCharges.fillna(0)
    z["Services"] = z[[
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]].eq("Yes").sum(axis=1)
    return z

a, b = features(a), features(b)

# Сохраняем подготовленные сплиты для частей 2 и 3 (чтобы не дублировать логику)
a.assign(Churn=u).to_parquet(out / "train_feat.parquet", index=False)
b.assign(Churn=v).to_parquet(out / "test_feat.parquet", index=False)

navy, teal, red = "#22466B", "#127D78", "#C95131"
plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False
})

def save(name):
    plt.savefig(out / f"{name}.png", dpi=210, bbox_inches="tight")
    plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
for ax, counts, labels in [
    (axes[0], y.value_counts(), ["Остались", "Ушли"]),
    (axes[1], a.Contract.value_counts(), ["Месяц", "Год", "Два года"]),
]:
    bars = ax.barh(labels, counts, color=[navy, red, teal][:len(counts)])
    text = [f" {n}  ({n/counts.sum():.1%})" for n in counts]
    ax.bar_label(bars, labels=text)
    ax.set_xlim(0, counts.max() * 1.65)
    ax.invert_yaxis()
    ax.set_xticks([])
axes[0].set_title("Все клиенты")
axes[1].set_title("Договоры в обучающей части")
save("classes")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for ax, c, label in zip(axes, nums, ["Стаж, мес.", "Плата за месяц", "Сумма платежей"]):
    ax.hist(a[c], bins=18, color=teal, edgecolor="white")
    ax.set_title(label)
axes[0].set_ylabel("Число клиентов")
save("hist")

rates = u.groupby([a.Contract, a.tenure <= 12]).mean().unstack()
rates.columns = ["Свыше года", "До года включительно"]
rates.index = ["Месяц", "Год", "Два года"]
ax = (100 * rates).plot.bar(figsize=(8, 3.6), rot=0, color=[navy, red])
for group in ax.containers:
    ax.bar_label(group, fmt="%.1f%%", padding=3)
ax.set(xlabel="Срок договора", ylabel="Доля уходов, %", ylim=(0, 60))
save("rates")