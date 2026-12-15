"""
Final Project Data Mining — Klasifikasi Risiko Penyakit Jantung (UCI Cleveland)
Metodologi : CRISP-DM
Dataset    : UCI Machine Learning Repository — Heart Disease (Cleveland, ID 45)
Output     :
  1. FP-DM-KELAS-NO-DATASET.csv  (dataset mentah sebelum Data Preparation)
  2. gambar_3_1_eda.png          (grafik EDA untuk Gambar 3.1 di laporan)
  3. gambar_3_2_evaluasi.png     (Confusion Matrix & Kurva ROC untuk Gambar 3.2 di laporan)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

# ==============================================================================
# 1. UNDUH & SIMPAN DATASET MENTAH (SEBELUM DATA PREPARATION)
# ==============================================================================
RAW_CSV = "FP-DM-KELAS-NO-DATASET.csv"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]

def get_raw_dataset():
    if os.path.exists(RAW_CSV):
        print(f"[INFO] Memuat dataset mentah lokal: {RAW_CSV}")
        return pd.read_csv(RAW_CSV, dtype=str)

    print("[INFO] Mengunduh dataset mentah Cleveland dari UCI Machine Learning Repository...")
    try:
        df_raw = pd.read_csv(UCI_URL, names=COLUMNS, dtype=str)
        df_raw.to_csv(RAW_CSV, index=False)
        print(f"[SUKSES] Dataset mentah tersimpan sebagai: {RAW_CSV}")
        return df_raw
    except Exception as e:
        print(f"[INFO] Unduhan URL langsung gagal ({e}), mencoba paket ucimlrepo...")
        from ucimlrepo import fetch_ucirepo
        hd = fetch_ucirepo(id=45)
        df_raw = hd.data.original.copy()
        df_raw = df_raw[COLUMNS].fillna("?").astype(str)
        df_raw.to_csv(RAW_CSV, index=False)
        print(f"[SUKSES] Dataset mentah tersimpan via ucimlrepo sebagai: {RAW_CSV}")
        return df_raw

raw_df = get_raw_dataset()

# ==============================================================================
# 2. DATA UNDERSTANDING & EDA
# ==============================================================================
print("\n================ DATA UNDERSTANDING ================")
print(f"Dimensi dataset mentah : {raw_df.shape[0]} baris x {raw_df.shape[1]} kolom")
print(f"Jumlah baris duplikat  : {raw_df.duplicated().sum()}")

missing_q = (raw_df == "?").sum()
print("\nJumlah missing values berkode '?' per kolom:")
print(missing_q[missing_q > 0])

# Konversi '?' menjadi NaN untuk analisis & pemodelan
df = raw_df.replace("?", np.nan).apply(pd.to_numeric, errors="coerce")
df["target"] = (df["num"] > 0).astype(int)

vc = df["target"].value_counts().sort_index()
print("\nDistribusi kelas target setelah binerisasi:")
print(f"  Kelas 0 (Tidak Berisiko) : {vc[0]} ({vc[0]/len(df)*100:.2f}%)")
print(f"  Kelas 1 (Berisiko)       : {vc[1]} ({vc[1]/len(df)*100:.2f}%)")

# Visualisasi EDA (disimpan ke gambar_3_1_eda.png)
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel 1: Distribusi Target
sns.countplot(x="target", data=df, ax=axes[0], palette=["#4C72B0", "#C44E52"])
axes[0].set_title("Distribusi Kelas Target", fontweight="bold")
axes[0].set_xticklabels(["0: Tidak Berisiko", "1: Berisiko"])
axes[0].set_xlabel("")
axes[0].set_ylabel("Jumlah Pasien")
for p in axes[0].patches:
    axes[0].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height() + 2),
                     ha="center", fontweight="bold")

# Panel 2: Distribusi Usia per Target
sns.histplot(data=df, x="age", hue="target", kde=True, bins=15, ax=axes[1],
             palette={0: "#4C72B0", 1: "#C44E52"})
axes[1].set_title("Distribusi Usia Berdasarkan Risiko", fontweight="bold")
axes[1].set_xlabel("Usia (Tahun)")
axes[1].set_ylabel("Frekuensi")

# Panel 3: Heatmap Korelasi Fitur Numerik
num_eda = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "target"]
corr = df[num_eda].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[2], square=True, cbar_kws={"shrink": 0.8})
axes[2].set_title("Heatmap Korelasi Fitur Numerik", fontweight="bold")

plt.tight_layout()
plt.savefig("gambar_3_1_eda.png", dpi=180, bbox_inches="tight")
plt.close()
print("[SUKSES] Grafik EDA disimpan ke: gambar_3_1_eda.png")

# ==============================================================================
# 3. DATA PREPARATION (BEBAS DATA LEAKAGE DENGAN PIPELINE)
# ==============================================================================
X = df.drop(columns=["num", "target"])
y = df["target"]

num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nStratified Split (80:20) -> Train: {len(X_train)} baris | Test: {len(X_test)} baris")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
    ]
)

# ==============================================================================
# 4. MODELING & EVALUATION
# ==============================================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
fitted_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "CV Accuracy (Mean ± SD)": f"{cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%",
        "Test Accuracy": f"{accuracy_score(y_test, y_pred)*100:.2f}%",
        "Precision": f"{precision_score(y_test, y_pred)*100:.2f}%",
        "Recall": f"{recall_score(y_test, y_pred)*100:.2f}%",
        "F1-Score": f"{f1_score(y_test, y_pred)*100:.2f}%",
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "_auc_num": roc_auc_score(y_test, y_prob),
        "_rec_num": recall_score(y_test, y_pred)
    })

res_df = pd.DataFrame(results).sort_values(by=["_auc_num", "_rec_num"], ascending=False)
best_model_name = res_df.iloc[0]["Model"]

print("\n================ HASIL EVALUASI MODEL (SALIN KE TABEL 3.4) ================")
print(res_df.drop(columns=["_auc_num", "_rec_num"]).to_string(index=False))
print(f"\n>>> Model Terbaik (berdasarkan ROC-AUC & Recall): {best_model_name}")

# Simpan grafik Confusion Matrix (Model Terbaik) + Kurva ROC semua model
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

best_pipe = fitted_pipelines[best_model_name]
y_pred_best = best_pipe.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Prediksi 0 (Sehat)", "Prediksi 1 (Berisiko)"],
            yticklabels=["Aktual 0 (Sehat)", "Aktual 1 (Berisiko)"],
            annot_kws={"size": 13, "weight": "bold"})
axes[0].set_title(f"Confusion Matrix — {best_model_name} (Test Set, N=61)", fontweight="bold")
axes[0].set_xlabel("Prediksi Model")
axes[0].set_ylabel("Label Aktual")

for name, pipe in fitted_pipelines.items():
    y_prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    axes[1].plot(fpr, tpr, lw=2.2, label=f"{name} (AUC = {auc_val:.4f})")

axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline (AUC = 0.50)")
axes[1].set_title("Perbandingan Kurva ROC pada Test Set", fontweight="bold")
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig("gambar_3_2_evaluasi.png", dpi=180, bbox_inches="tight")
plt.close()
print("[SUKSES] Grafik Evaluasi disimpan ke: gambar_3_2_evaluasi.png")

# Tampilkan Top 10 Feature Importance dari Random Forest
rf_pipe = fitted_pipelines["Random Forest"]
feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
importances = rf_pipe.named_steps["classifier"].feature_importances_
imp_df = pd.DataFrame({"Fitur": feature_names, "Importance": importances}).sort_values("Importance", ascending=False)
print("\n================ TOP 10 FITUR BERPENGARUH (RANDOM FOREST) ================")
print(imp_df.head(10).to_string(index=False))
