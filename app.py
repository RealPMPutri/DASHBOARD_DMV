import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# =========================================================
# PAGE CONFIG & THEME
# =========================================================
st.set_page_config(
    page_title="Telco Customer Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

CREAM = "#F7F5EF"
SAGE = "#78936F"
DARK_SAGE = "#405B43"
PALE_SAGE = "#E8EDE4"
DARK = "#303A31"
TAN = "#D18B52"
CHURN_YES = "#C65D4B"
CHURN_NO = "#547C61"
PALETTE = ["#547C61", "#C65D4B", "#D18B52", "#547C9A", "#9275A5", "#8A8068", "#3E5960", "#B47A78"]

st.markdown(f"""
<style>
.stApp {{ background: {CREAM}; color: {DARK}; }}
[data-testid="stSidebar"] {{ background: {PALE_SAGE}; }}
h1,h2,h3 {{ color: {DARK}; }}
[data-testid="stMetric"] {{
  background: {PALE_SAGE}; border: 1px solid #D8E0D3;
  padding: 14px; border-radius: 12px;
}}
.stButton > button {{
  background: {DARK_SAGE}; color: white; border: 0;
  border-radius: 8px; padding: 0.5rem 1rem;
}}
div[data-testid="stDataFrame"] {{ border-radius: 10px; }}
</style>
""", unsafe_allow_html=True)

dashboard_title = st.sidebar.text_input("Judul dashboard", "Telco Customer Analytics")
st.title(f"🌿 {dashboard_title}")
st.caption("Customer overview · Data preparation · Exploratory analysis · Statistical testing · Segmentation · Churn prediction")

# =========================================================
# DATA LOADING & CLEANING
# =========================================================
@st.cache_data(show_spinner=False)
def clean_data(file_bytes):
    from io import BytesIO
    raw = pd.read_csv(BytesIO(file_bytes))
    required = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}")

    data = raw.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data.loc[(data["tenure"] == 0) & data["TotalCharges"].isna(), "TotalCharges"] = 0
    before = len(data)
    data = data.drop_duplicates().copy()
    duplicates_removed = before - len(data)
    data = data.dropna(subset=["Churn", "tenure", "MonthlyCharges", "TotalCharges"]).copy()
    data["Churn_Binary"] = data["Churn"].map({"Yes": 1, "No": 0})
    data = data.dropna(subset=["Churn_Binary"]).copy()
    return raw, data, duplicates_removed

uploaded = st.sidebar.file_uploader(
    "Upload Telco Customer Churn CSV",
    type=["csv"],
    help="Gunakan WA_Fn-UseC_-Telco-Customer-Churn.csv dari Kaggle."
)

if uploaded is None:
    st.info("⬅️ Upload file CSV melalui sidebar untuk membuka dashboard.")
    st.markdown("Dataset yang digunakan: **Telco Customer Churn** dari Kaggle.")
    st.link_button("Buka dataset Kaggle", "https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    st.stop()

try:
    raw_df, df, duplicates_removed = clean_data(uploaded.getvalue())
except Exception as exc:
    st.error(f"Gagal membaca dataset: {exc}")
    st.stop()

if df["Churn"].nunique() < 2:
    st.error("Kolom Churn harus memiliki dua kelas: Yes dan No.")
    st.stop()

# Sidebar filters (used for descriptive pages; model and clustering use filtered data)
st.sidebar.divider()
st.sidebar.subheader("Dashboard navigation")
page = st.sidebar.radio(
    "Pilih halaman",
    [
        "1. Overview",
        "2. Data Cleaning & Preprocessing",
        "3. Exploratory Data Analysis",
        "4. Statistical Analysis",
        "5. Customer Segmentation",
        "6. Churn Prediction"
    ]
)

if "Contract" in df.columns:
    contract_options = sorted(df["Contract"].dropna().unique().tolist())
    selected_contracts = st.sidebar.multiselect(
        "Filter contract",
        contract_options,
        default=contract_options
    )
    view = df[df["Contract"].isin(selected_contracts)].copy()
else:
    view = df.copy()

if view.empty:
    st.warning("Tidak ada data pada filter yang dipilih. Ubah filter Contract di sidebar.")
    st.stop()

# =========================================================
# HELPERS
# =========================================================
def chart_layout(fig, height=420):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=CREAM,
        plot_bgcolor=CREAM,
        font=dict(color=DARK, size=13),
        height=height,
        margin=dict(l=55, r=25, t=75, b=65),
        title=dict(font=dict(size=18, color=DARK), x=0.02, xanchor="left"),
        legend=dict(font=dict(size=12), bgcolor="rgba(247,245,239,0.75)"),
        xaxis=dict(showline=True, linewidth=1, linecolor="#687568", gridcolor="#D9DED5", zeroline=False),
        yaxis=dict(showline=True, linewidth=1, linecolor="#687568", gridcolor="#D9DED5", zeroline=False)
    )
    return fig

def cramers_v(table, chi2):
    n = table.to_numpy().sum()
    r, k = table.shape
    if n <= 1 or min(r, k) <= 1:
        return np.nan
    phi2 = chi2 / n
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return np.sqrt(phi2_corr / denom) if denom > 0 else np.nan

def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])

# =========================================================
# 1. OVERVIEW
# =========================================================
if page == "1. Overview":
    st.header("Customer Overview")
    n = len(view)
    churned = int((view["Churn"] == "Yes").sum())
    retained = int((view["Churn"] == "No").sum())
    churn_rate = view["Churn_Binary"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{n:,}")
    c2.metric("Churned customers", f"{churned:,}")
    c3.metric("Retained customers", f"{retained:,}")
    c4.metric("Churn rate", f"{churn_rate:.1f}%")

    st.divider()
    left, right = st.columns(2)
    with left:
        churn_dist = view["Churn"].value_counts().rename_axis("Churn").reset_index(name="Customers")
        fig = px.pie(churn_dist, names="Churn", values="Customers", hole=0.55,
                     color="Churn", color_discrete_map={"No": CHURN_NO, "Yes": CHURN_YES},
                     title="Customer churn distribution")
        fig.update_traces(textinfo="label+percent", textfont_size=13)
        fig.update_layout(showlegend=True)
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    with right:
        contract_churn = view.groupby("Contract", observed=False)["Churn_Binary"].mean().mul(100).reset_index(name="Churn rate")
        fig = px.bar(contract_churn, x="Contract", y="Churn rate",
                     color="Contract", color_discrete_sequence=PALETTE,
                     title="Churn rate by contract", text_auto=".1f")
        fig.update_layout(xaxis_title="Jenis kontrak", yaxis_title="Churn rate (%)")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.subheader("Dataset preview")
    st.dataframe(view.drop(columns=["Churn_Binary"], errors="ignore").head(15), use_container_width=True)
    st.caption("Angka pada halaman Overview mengikuti filter Contract di sidebar.")

# =========================================================
# 2. DATA CLEANING & PREPROCESSING
# =========================================================
elif page == "2. Data Cleaning & Preprocessing":
    st.header("Data Cleaning & Preprocessing")
    st.write("Tahapan pemeriksaan dan penyiapan data sebelum analisis lebih lanjut.")
    a, b, c = st.columns(3)
    a.metric("Baris data awal", f"{len(raw_df):,}")
    b.metric("Baris setelah cleaning", f"{len(df):,}")
    c.metric("Duplikasi dihapus", f"{duplicates_removed:,}")

    cleaning_steps = pd.DataFrame([
        {"Tahap": "1. Import dataset", "Proses": "Membaca file CSV yang diunggah", "Hasil": f"{len(raw_df):,} baris awal"},
        {"Tahap": "2. Konversi TotalCharges", "Proses": "Mengubah TotalCharges menjadi numerik", "Hasil": "Nilai yang tidak dapat dikonversi menjadi missing"},
        {"Tahap": "3. Penanganan tenure = 0", "Proses": "TotalCharges kosong pada pelanggan baru diisi 0", "Hasil": "Nilai biaya total konsisten untuk pelanggan baru"},
        {"Tahap": "4. Hapus duplikasi", "Proses": "Menghapus baris duplikat", "Hasil": f"{duplicates_removed:,} baris dihapus"},
        {"Tahap": "5. Missing value", "Proses": "Menghapus baris dengan missing pada variabel penting", "Hasil": f"{len(df):,} baris tersisa"},
        {"Tahap": "6. Encoding target", "Proses": "Churn Yes = 1 dan No = 0", "Hasil": "Kolom Churn_Binary dibuat"}
    ])
    st.subheader("Tahapan cleaning")
    st.dataframe(cleaning_steps, hide_index=True, use_container_width=True)

    st.subheader("Pemeriksaan kualitas data setelah cleaning")
    quality = pd.DataFrame({
        "Variabel": df.columns,
        "Tipe data": [str(df[col].dtype) for col in df.columns],
        "Missing values": [int(df[col].isna().sum()) for col in df.columns],
        "Jumlah nilai unik": [int(df[col].nunique(dropna=True)) for col in df.columns]
    })
    st.dataframe(quality, hide_index=True, use_container_width=True)

    st.subheader("Distribusi target setelah cleaning")
    balance = df["Churn"].value_counts().rename_axis("Status Churn").reset_index(name="Jumlah pelanggan")
    balance["Persentase (%)"] = balance["Jumlah pelanggan"] / len(df) * 100
    fig = px.bar(balance, x="Status Churn", y="Jumlah pelanggan", color="Status Churn",
                 color_discrete_map={"No": CHURN_NO, "Yes": CHURN_YES}, text="Jumlah pelanggan",
                 title="Distribusi pelanggan setelah preprocessing")
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Status churn", yaxis_title="Jumlah pelanggan")
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    st.caption("Catatan: TotalCharges kosong pada tenure = 0 diisi 0. Baris dengan missing value yang belum terselesaikan dan baris duplikat dihapus.")

# =========================================================
# 3. EDA
# =========================================================
elif page == "3. Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    numeric_vars = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in view.columns]
    categorical_vars = [c for c in [
        "gender", "SeniorCitizen", "Partner", "Dependents", "InternetService",
        "Contract", "PaymentMethod", "OnlineSecurity", "TechSupport",
        "PaperlessBilling"
    ] if c in view.columns]

    a, b = st.columns(2)
    with a:
        var = st.selectbox("Numerical variable", numeric_vars)
        fig = px.histogram(view, x=var, color="Churn", marginal="box", barmode="overlay",
                           opacity=0.72, color_discrete_map={"No": CHURN_NO, "Yes": CHURN_YES},
                           title=f"Distribution of {var} by churn")
        fig.update_layout(xaxis_title=var, yaxis_title="Jumlah pelanggan", legend_title="Status churn")
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    with b:
        cat = st.selectbox("Categorical variable", categorical_vars)
        grouped = view.groupby([cat, "Churn"], observed=False).size().reset_index(name="Customers")
        fig = px.bar(grouped, x=cat, y="Customers", color="Churn", barmode="group",
                     color_discrete_map={"No": CHURN_NO, "Yes": CHURN_YES},
                     title=f"Customer count by {cat}")
        fig.update_layout(xaxis_title=cat, yaxis_title="Jumlah pelanggan", legend_title="Status churn")
        fig.update_xaxes(tickangle=-25)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.subheader("Numerical summary by churn")
    summary = view.groupby("Churn")[numeric_vars].agg(["count", "mean", "median", "std"]).round(2)
    st.dataframe(summary, use_container_width=True)

    st.subheader("Correlation among numerical variables")
    corr = view[numeric_vars].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-1, zmax=1,
                    title="Correlation matrix")
    fig.update_layout(xaxis_title="Variabel", yaxis_title="Variabel")
    st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

# =========================================================
# 4. STATISTICAL ANALYSIS
# =========================================================
elif page == "4. Statistical Analysis":
    st.header("Statistical Analysis")
    st.write("Uji hubungan variabel kategorik dengan Churn menggunakan Chi-Square, "
             "dan perbedaan distribusi variabel numerik menggunakan Mann–Whitney U.")

    cat_candidates = [c for c in [
        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod"
    ] if c in view.columns]

    if cat_candidates:
        chi_rows = []
        for col in cat_candidates:
            tab = pd.crosstab(view[col], view["Churn"])
            if tab.shape[0] >= 2 and tab.shape[1] == 2:
                chi2, p, dof, expected = chi2_contingency(tab)
                chi_rows.append({
                    "Variable": col,
                    "Chi-square": chi2,
                    "df": dof,
                    "p-value": p,
                    "Cramer's V": cramers_v(tab, chi2),
                    "Decision (5%)": "Significant" if p < 0.05 else "Not significant"
                })
        st.subheader("Chi-Square Test of Independence")
        chi_df = pd.DataFrame(chi_rows).sort_values("Cramer's V", ascending=False)
        st.dataframe(chi_df.round(4), use_container_width=True)
        st.caption("Cramer's V menunjukkan kekuatan asosiasi, bukan arah hubungan. Signifikansi tidak membuktikan sebab-akibat.")

    st.subheader("Mann–Whitney U Test")
    mw_rows = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in view.columns:
            yes = view.loc[view["Churn"] == "Yes", col].dropna()
            no = view.loc[view["Churn"] == "No", col].dropna()
            if len(yes) and len(no):
                stat, p = mannwhitneyu(yes, no, alternative="two-sided")
                mw_rows.append({
                    "Variable": col,
                    "Median (Churn=Yes)": yes.median(),
                    "Median (Churn=No)": no.median(),
                    "U statistic": stat,
                    "p-value": p,
                    "Decision (5%)": "Significant" if p < 0.05 else "Not significant"
                })
    st.dataframe(pd.DataFrame(mw_rows).round(4), use_container_width=True)
    st.caption("Mann–Whitney menguji perbedaan distribusi/ranking dua kelompok; interpretasi median perlu melihat bentuk distribusi.")

# =========================================================
# 5. CLUSTERING: FAIR COMPARISON ON SAME SAMPLE
# =========================================================
elif page == "5. Customer Segmentation":
    st.header("Customer Segmentation")
    st.write("Cluster dibentuk tanpa memasukkan kolom Churn. Churn rate baru digunakan setelah cluster terbentuk untuk memahami profil risiko.")

    feature_candidates = [
        "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
        "Partner", "Dependents", "Contract", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
        "PaperlessBilling", "PaymentMethod"
    ]
    features = [c for c in feature_candidates if c in view.columns]
    X_raw = view[features].copy()

    max_sample = min(1800, len(X_raw))
    default_sample = min(1200, max_sample)
    sample_n = st.slider("Jumlah sampel untuk membandingkan algoritma", min_value=min(300, max_sample),
                         max_value=max_sample, value=default_sample, step=100 if max_sample >= 400 else 1)
    random_state = 42
    sample_idx = X_raw.sample(n=sample_n, random_state=random_state).index
    X_sample_raw = X_raw.loc[sample_idx]
    y_sample = view.loc[sample_idx, "Churn"].reset_index(drop=True)

    prep = make_preprocessor(X_sample_raw)
    Xs = prep.fit_transform(X_sample_raw)
    if hasattr(Xs, "toarray"):
        Xs = Xs.toarray()

    st.markdown("#### Configure algorithms")
    col1, col2, col3 = st.columns(3)
    with col1:
        kmeans_k = st.slider("K-Means: number of clusters", 2, 8, 4)
    with col2:
        db_eps = st.slider("DBSCAN: epsilon", 0.5, 5.0, 2.0, 0.1)
        db_min = st.slider("DBSCAN: min samples", 3, 30, 10)
    with col3:
        hier_k = st.slider("Hierarchical: number of clusters", 2, 8, 4)

    with st.spinner("Running K-Means, DBSCAN, and Hierarchical clustering..."):
        km_labels = KMeans(n_clusters=kmeans_k, random_state=42, n_init=10).fit_predict(Xs)
        db_labels = DBSCAN(eps=db_eps, min_samples=db_min).fit_predict(Xs)
        hi_labels = AgglomerativeClustering(n_clusters=hier_k, linkage="ward").fit_predict(Xs)

    def evaluate_labels(Xmat, labels, name):
        labels = np.asarray(labels)
        valid = labels != -1
        clean_labels = labels[valid]
        n_clusters = len(np.unique(clean_labels))
        coverage = valid.mean()
        if n_clusters < 2 or n_clusters >= len(clean_labels):
            return {"Algorithm": name, "Clusters (excluding noise)": n_clusters,
                    "Coverage": coverage, "Silhouette": np.nan,
                    "Davies-Bouldin": np.nan, "Calinski-Harabasz": np.nan}
        # Same observations are evaluated for each algorithm except DBSCAN noise.
        return {"Algorithm": name, "Clusters (excluding noise)": n_clusters,
                "Coverage": coverage,
                "Silhouette": silhouette_score(Xmat[valid], clean_labels),
                "Davies-Bouldin": davies_bouldin_score(Xmat[valid], clean_labels),
                "Calinski-Harabasz": calinski_harabasz_score(Xmat[valid], clean_labels)}

    eval_df = pd.DataFrame([
        evaluate_labels(Xs, km_labels, "K-Means"),
        evaluate_labels(Xs, db_labels, "DBSCAN"),
        evaluate_labels(Xs, hi_labels, "Hierarchical")
    ])
    st.subheader("Algorithm comparison")
    st.dataframe(eval_df.round(4), use_container_width=True)
    st.caption("Silhouette lebih tinggi umumnya lebih baik; Davies-Bouldin lebih rendah lebih baik; Calinski-Harabasz lebih tinggi lebih baik. DBSCAN coverage menunjukkan proporsi data yang bukan noise.")

    # Select best among valid algorithms using silhouette, with DBSCAN coverage displayed as a caution.
    valid_eval = eval_df.dropna(subset=["Silhouette"]).copy()
    if valid_eval.empty:
        st.warning("Belum ada algoritma dengan setidaknya dua cluster valid. Ubah parameter DBSCAN atau jumlah cluster.")
        st.stop()
    best_row = valid_eval.sort_values("Silhouette", ascending=False).iloc[0]
    best_name = best_row["Algorithm"]
    labels_map = {"K-Means": km_labels, "DBSCAN": db_labels, "Hierarchical": hi_labels}
    best_labels = labels_map[best_name]

    st.success(f"Algoritma dengan Silhouette Score tertinggi pada pengaturan ini: {best_name}. "
               "Ini adalah pilihan berdasarkan metrik internal, bukan bukti bahwa segmentasi paling berguna secara bisnis.")

    result = view.loc[sample_idx].copy().reset_index(drop=True)
    result["Cluster"] = best_labels
    result["Churn_Binary"] = result["Churn"].map({"Yes": 1, "No": 0})

    st.subheader(f"Cluster profile — {best_name}")
    profile = result.groupby("Cluster").agg(
        Customers=("Churn", "size"),
        Avg_Tenure=("tenure", "mean"),
        Avg_Monthly_Charges=("MonthlyCharges", "mean"),
        Avg_Total_Charges=("TotalCharges", "mean"),
        Churn_Rate=("Churn_Binary", "mean")
    ).reset_index()
    profile["Churn_Rate"] *= 100
    profile["Customer_Share"] = profile["Customers"] / len(result) * 100
    st.dataframe(profile.round(2), use_container_width=True)

    non_noise = result[result["Cluster"] != -1]
    if not non_noise.empty:
        fig = px.bar(profile, x="Cluster", y="Churn_Rate", color="Churn_Rate",
                     color_continuous_scale="YlGn",
                     title="Churn rate by cluster (%)",
                     hover_data=["Customers", "Customer_Share"])
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    # PCA visualization on same sample
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)
    pca_df = pd.DataFrame({
        "PC1": coords[:, 0], "PC2": coords[:, 1],
        "Cluster": best_labels.astype(str),
        "Churn": y_sample.values
    })
    fig = px.scatter(pca_df, x="PC1", y="PC2", color="Cluster", symbol="Churn",
                     color_discrete_sequence=PALETTE,
                     title=f"PCA view — {best_name}",
                     opacity=0.82)
    fig.update_layout(xaxis_title="Principal Component 1 (PC1)", yaxis_title="Principal Component 2 (PC2)",
                      legend_title="Cluster / Churn")
    st.plotly_chart(chart_layout(fig, 500), use_container_width=True)
    st.caption(f"PC1 + PC2 explain {pca.explained_variance_ratio_.sum()*100:.1f}% of variance. PCA is only a 2D visualization; clustering used the preprocessed feature matrix.")

    st.subheader("Interpreting churn-risk segments")
    risk_profile = profile[profile["Cluster"] != -1].sort_values("Churn_Rate", ascending=False)
    if not risk_profile.empty:
        high = risk_profile.iloc[0]
        st.write(f"Cluster **{int(high['Cluster'])}** has the highest observed churn rate in this sample "
                 f"({high['Churn_Rate']:.1f}%, n={int(high['Customers'])}). "
                 "Review its tenure, contract, charges, and service profile before deciding on a retention action.")
    if (result["Cluster"] == -1).any():
        st.info("Label -1 pada DBSCAN berarti noise/outlier, bukan segmen pelanggan reguler. Jangan menyamakannya dengan cluster.")

    st.download_button(
        "Download hasil segmentasi CSV",
        result.to_csv(index=False).encode("utf-8"),
        file_name="telco_customer_segments.csv",
        mime="text/csv"
    )

# =========================================================
# 6. CHURN PREDICTION
# =========================================================
elif page == "6. Churn Prediction":
    st.header("Churn Prediction")
    st.write("Model dilatih dan diuji pada data terfilter dengan stratified holdout test set. CustomerID dan Churn tidak menjadi fitur prediktor.")

    target = df["Churn_Binary"]
    X = df.drop(columns=["customerID", "Churn", "Churn_Binary"], errors="ignore")
    y = target

    test_size = st.slider("Test size", 0.15, 0.35, 0.20, 0.05)
    model_choice = st.selectbox("Prediction model", ["Logistic Regression", "Random Forest"])

    if st.button("Train model and evaluate", type="primary"):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        preprocessor = make_preprocessor(X_train)
        if model_choice == "Logistic Regression":
            classifier = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
        else:
            classifier = RandomForestClassifier(
                n_estimators=180, max_depth=12, min_samples_split=5,
                class_weight="balanced", random_state=42, n_jobs=-1
            )
        pipe = Pipeline([("preprocessor", preprocessor), ("model", classifier)])
        with st.spinner("Training model..."):
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            prob = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "PR-AUC": average_precision_score(y_test, prob)
        }
        st.success("Training and evaluation completed.")
        cols = st.columns(3)
        for i, (name, value) in enumerate(metrics.items()):
            cols[i % 3].metric(name, f"{value:.3f}")

        cm = confusion_matrix(y_test, pred)
        fig = px.imshow(cm, text_auto=True, x=["Predicted No", "Predicted Yes"],
                        y=["Actual No", "Actual Yes"], color_continuous_scale="YlGnBu",
                        title="Confusion matrix")
        fig.update_layout(xaxis_title="Prediksi model", yaxis_title="Kondisi aktual")
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True)

        st.subheader("Interpretation guide")
        st.markdown("""
        - **Recall**: proporsi pelanggan churn aktual yang berhasil terdeteksi. Penting bila perusahaan ingin meminimalkan pelanggan berisiko yang terlewat.
        - **Precision**: proporsi prediksi churn yang benar. Penting agar biaya penawaran retensi tidak terbuang terlalu banyak.
        - **PR-AUC**: ringkasan precision-recall; berguna ketika kelas churn dan non-churn tidak seimbang.
        - **ROC-AUC**: kemampuan model mengurutkan pelanggan churn lebih tinggi daripada non-churn.

        Pemilihan model akhir perlu mempertimbangkan biaya false positive dan false negative, bukan hanya satu metrik.
        """)

