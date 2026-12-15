"""
Aplikasi Dashboard Interaktif Streamlit — Final Project Data Mining
Studi Kasus : Klasifikasi Risiko Penyakit Jantung (UCI Heart Disease — Cleveland)
Konsisten 100% dengan skrip utama FP-DM-KELAS-NO-KODEPROGRAM.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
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

st.set_page_config(
    page_title="Final Project Data Mining — Klasifikasi Penyakit Jantung",
    page_icon="❤️",
    layout="wide"
)

RAW_CSV = "FP-DM-KELAS-NO-DATASET.csv"
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]

@st.cache_data
def load_data():
    if os.path.exists(RAW_CSV):
        raw_df = pd.read_csv(RAW_CSV, dtype=str)
    else:
        raw_df = pd.read_csv(UCI_URL, names=COLUMNS, dtype=str)
    df = raw_df.replace("?", np.nan).apply(pd.to_numeric, errors="coerce")
    df["target"] = (df["num"] > 0).astype(int)
    return raw_df, df

@st.cache_resource
def train_and_evaluate(df):
    X = df.drop(columns=["num", "target"])
    y = df["target"]

    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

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

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    pipelines = {}

    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "CV Accuracy (Mean ± SD)": f"{cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%",
            "Test Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision (%)": round(precision_score(y_test, y_pred) * 100, 2),
            "Recall (%)": round(recall_score(y_test, y_pred) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, y_pred) * 100, 2),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
        })

    eval_df = pd.DataFrame(rows).sort_values(by=["ROC-AUC", "Recall (%)"], ascending=False).reset_index(drop=True)
    return X_test, y_test, eval_df, pipelines

raw_df, df = load_data()
X_test, y_test, eval_df, pipelines = train_and_evaluate(df)
best_model_name = eval_df.iloc[0]["Model"]

# --- HEADER & SIDEBAR ---
st.title("❤️ Klasifikasi Risiko Penyakit Jantung (UCI Heart Disease — Cleveland)")
st.markdown(
    "**Final Project Data Mining (CRISP-DM)** | Sumber Data: *UCI Machine Learning Repository (ID 45, Cleveland Clinic Foundation)*"
)

page = st.sidebar.radio(
    "Navigasi Halaman:",
    [
        "1. Ringkasan Data & EDA",
        "2. Evaluasi & Perbandingan Model",
        "3. Analisis Fitur Berpengaruh",
        "4. Simulasi Prediksi Pasien"
    ]
)
st.sidebar.markdown("---")
st.sidebar.info(
    f"**Model Terbaik:** {best_model_name}\n\n"
    f"- Test Accuracy: **{eval_df.iloc[0]['Test Accuracy (%)']}%**\n"
    f"- Recall: **{eval_df.iloc[0]['Recall (%)']}%**\n"
    f"- ROC-AUC: **{eval_df.iloc[0]['ROC-AUC']}**"
)

# --- HALAMAN 1: EDA ---
if page == "1. Ringkasan Data & EDA":
    st.header("1. Data Understanding & Exploratory Data Analysis (EDA)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Pasien", f"{len(df)} baris", "13 fitur + 1 target")
    c2.metric("Missing Values Mentah", "6 sel ('?')", "ca: 4, thal: 2 (~1,98%)")
    c3.metric("Kelas 0 (Tidak Berisiko)", f"{(df['target']==0).sum()} pasien", f"{(df['target']==0).mean()*100:.2f}%")
    c4.metric("Kelas 1 (Berisiko)", f"{(df['target']==1).sum()} pasien", f"{(df['target']==1).mean()*100:.2f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Kelas Target")
        fig1, ax1 = plt.subplots(figsize=(5.5, 4))
        sns.countplot(x="target", data=df, palette=["#4C72B0", "#C44E52"], ax=ax1)
        ax1.set_xticklabels(["0: Tidak Berisiko", "1: Berisiko"])
        ax1.set_xlabel("")
        ax1.set_ylabel("Jumlah Pasien")
        st.pyplot(fig1)

    with col2:
        st.subheader("Distribusi Usia Berdasarkan Risiko")
        fig2, ax2 = plt.subplots(figsize=(5.5, 4))
        sns.histplot(data=df, x="age", hue="target", kde=True, bins=15,
                     palette={0: "#4C72B0", 1: "#C44E52"}, ax=ax2)
        ax2.set_xlabel("Usia (Tahun)")
        ax2.set_ylabel("Frekuensi")
        st.pyplot(fig2)

    st.subheader("Heatmap Korelasi Fitur Numerik terhadap Target")
    num_eda = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "target"]
    fig3, ax3 = plt.subplots(figsize=(8, 4.8))
    sns.heatmap(df[num_eda].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax3)
    st.pyplot(fig3)

    with st.expander("Lihat Pratinjau Dataset Mentah (10 Baris Pertama)"):
        st.dataframe(raw_df.head(10), use_container_width=True)

# --- HALAMAN 2: EVALUASI MODEL ---
elif page == "2. Evaluasi & Perbandingan Model":
    st.header("2. Evaluasi & Perbandingan Algoritma Klasifikasi")
    st.markdown(
        "Seluruh transformasi (*SimpleImputer*, *StandardScaler*, *OneHotEncoder*) dibungkus dalam "
        "`Scikit-Learn Pipeline` setelah `Stratified Train-Test Split (80:20)` sehingga bebas dari *data leakage*."
    )
    st.dataframe(eval_df, use_container_width=True)

    selected_model = st.selectbox("Pilih model untuk melihat Confusion Matrix:", list(pipelines.keys()), index=list(pipelines.keys()).index(best_model_name))
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"Confusion Matrix — {selected_model}")
        y_pred = pipelines[selected_model].predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.2))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm,
                    xticklabels=["Prediksi 0", "Prediksi 1"],
                    yticklabels=["Aktual 0", "Aktual 1"],
                    annot_kws={"size": 14, "weight": "bold"})
        ax_cm.set_xlabel("Prediksi Model")
        ax_cm.set_ylabel("Label Aktual")
        st.pyplot(fig_cm)

    with col2:
        st.subheader("Perbandingan Kurva ROC (Test Set)")
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4.2))
        for name, pipe in pipelines.items():
            y_prob = pipe.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = roc_auc_score(y_test, y_prob)
            ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
        ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend(loc="lower right")
        st.pyplot(fig_roc)

# --- HALAMAN 3: FITUR BERPENGARUH ---
elif page == "3. Analisis Fitur Berpengaruh":
    st.header("3. Analisis Fitur Klinis yang Paling Berpengaruh")
    rf_pipe = pipelines["Random Forest"]
    feat_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["classifier"].feature_importances_
    imp_df = pd.DataFrame({"Fitur": feat_names, "Importance": importances}).sort_values("Importance", ascending=False).head(12)

    fig_imp, ax_imp = plt.subplots(figsize=(9, 5))
    sns.barplot(data=imp_df, x="Importance", y="Fitur", palette="viridis", ax=ax_imp)
    ax_imp.set_title("Top 12 Fitur Paling Berpengaruh (Random Forest Feature Importance)", fontweight="bold")
    st.pyplot(fig_imp)
    st.dataframe(imp_df.reset_index(drop=True), use_container_width=True)

# --- HALAMAN 4: SIMULASI PREDIKSI ---
else:
    st.header("4. Simulasi Prediksi Risiko Penyakit Jantung")
    st.caption("Catatan: Simulasi ini merupakan prototipe skrining berbasis data historis, bukan diagnosis medis resmi.")

    model_choice = st.selectbox("Pilih Model Prediksi:", list(pipelines.keys()), index=list(pipelines.keys()).index(best_model_name))
    with st.form("pred_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Usia (age)", 25, 80, 55)
            sex = st.selectbox("Jenis Kelamin (sex)", [1, 0], format_func=lambda x: "1 - Laki-laki" if x == 1 else "0 - Perempuan")
            cp = st.selectbox("Tipe Nyeri Dada (cp)", [1, 2, 3, 4], format_func=lambda x: {1: "1 - Typical Angina", 2: "2 - Atypical Angina", 3: "3 - Non-anginal", 4: "4 - Asymptomatic"}[x])
            trestbps = st.number_input("Tekanan Darah Istirahat (trestbps, mm Hg)", 90, 210, 130)
            chol = st.number_input("Kolesterol Serum (chol, mg/dl)", 120, 570, 240)
        with c2:
            fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl (fbs)", [0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")
            restecg = st.selectbox("Hasil EKG Istirahat (restecg)", [0, 1, 2], format_func=lambda x: {0: "0 - Normal", 1: "1 - Kelainan ST-T", 2: "2 - Hipertrofi LV"}[x])
            thalach = st.slider("Detak Jantung Maksimum (thalach)", 70, 210, 150)
            exang = st.selectbox("Angina Akibat Olahraga (exang)", [0, 1], format_func=lambda x: "1 - Ya" if x == 1 else "0 - Tidak")
        with c3:
            oldpeak = st.slider("Depresi Segmen ST (oldpeak)", 0.0, 6.2, 1.0, step=0.1)
            slope = st.selectbox("Kemiringan ST Puncak (slope)", [1, 2, 3], format_func=lambda x: {1: "1 - Upsloping", 2: "2 - Flat", 3: "3 - Downsloping"}[x])
            ca = st.selectbox("Jumlah Pembuluh Darah Utama (ca)", [0, 1, 2, 3])
            thal = st.selectbox("Status Thalassemia (thal)", [3, 6, 7], format_func=lambda x: {3: "3 - Normal", 6: "6 - Fixed Defect", 7: "7 - Reversible Defect"}[x])

        submitted = st.form_submit_button("Prediksi Risiko Sekarang")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }])
        pipe = pipelines[model_choice]
        pred = pipe.predict(input_df)[0]
        prob = pipe.predict_proba(input_df)[0][1]

        if pred == 1:
            st.error(f"**Hasil Prediksi ({model_choice}): BERISIKO PENYAKIT JANTUNG** — Probabilitas Risiko: **{prob*100:.2f}%**")
        else:
            st.success(f"**Hasil Prediksi ({model_choice}): TIDAK BERISIKO / RISIKO RENDAH** — Probabilitas Risiko: **{prob*100:.2f}%**")
