import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="AutoValue | Prediksi Harga Mobil", page_icon="🚘", layout="wide")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "Car Sales Public.csv"
MODEL_PATH = BASE_DIR / "model_car_price.pkl"
INFO_PATH = BASE_DIR / "model_info.json"

TARGET = "Price ($)"
ORIGINAL_ATTRIBUTE_COUNT = 16
NUMERIC_FEATURES = []
CATEGORICAL_FEATURES = [
    "Company", "Model", "Engine", "Transmission",
    "Color", "Body Style", "Dealer_Region"
]
FEATURES = CATEGORICAL_FEATURES
RANDOM_STATE = 42
TEST_SIZE = 0.20

st.markdown("""
<style>
/* Sembunyikan hanya Deploy dan menu titik tiga; jangan sembunyikan toolbar
   karena tombol buka/tutup sidebar berada di area kontrol Streamlit. */
/* Selector Deploy berbeda antarversi Streamlit. Targetkan elemennya saja,
   bukan seluruh toolbar agar tombol sidebar tetap berfungsi. */
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
button[title="Deploy"],
#MainMenu {
  display:none !important;
  visibility:hidden !important;
}
html {font-size:17px !important;} /* Naik 1px dari ukuran dasar browser (16px). */
.stApp {background:#e9ecef;color:#252a31;}
/* Tema netral abu-abu, tanpa bidang putih mencolok. */
[data-testid="stMain"], [data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {color:#1e293b;}
[data-testid="stMain"] p {font-size:18px;}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {font-size:16px;}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,
[data-testid="stMain"] h3,[data-testid="stMain"] h4,
[data-testid="stMain"] label,[data-testid="stMain"] p,
[data-testid="stMain"] span {color:inherit;}
[data-testid="stSidebar"] {background:#101c32;}
/* Sidebar dimulai rapat dari atas; tombol collapse diposisikan di pojok kanan atas. */
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
  position:absolute !important;
  top:0 !important;
  right:6px !important;
  left:auto !important;
  width:34px !important;
  height:30px !important;
  min-height:30px !important;
  padding:0 !important;
  z-index:100 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button {
  position:absolute !important;
  top:0 !important;
  right:0 !important;
  left:auto !important;
  margin:0 !important;
  padding:2px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:0 !important;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0 !important;}
[data-testid="stSidebar"] [data-testid="stDivider"] {margin-top:0.35rem !important; margin-bottom:0.45rem !important;}
[data-testid="stSidebar"] hr {margin-top:0.35rem !important; margin-bottom:0.45rem !important;}
[data-testid="stSidebar"] * {color:#edf3ff !important;}
/* Tombol navigasi sidebar tanpa bullet, dengan highlight untuk halaman aktif. */
[data-testid="stSidebar"] [data-testid="stButton"] button {
  width:100%;
  justify-content:flex-start;
  text-align:left;
  border:0 !important;
  border-radius:7px !important;
  padding:9px 12px !important;
  min-height:38px;
  box-shadow:none !important;
  transition:background .15s ease,color .15s ease;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
  background:transparent !important;
  color:#edf3ff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
  background:#1b2c46 !important;
  color:#ffffff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
  background:#263b57 !important;
  color:#ffffff !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
  text-align:left !important;
  font-weight:500;
}
.section-note {color:#59636f !important;font-size:16.7px;margin-top:-8px;margin-bottom:18px;}
/* Dropdown dan menu pilihan dipaksa memakai abu-abu muda. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="select"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="select"] [role="combobox"] {
  background-color:#e1e4e8 !important;
  color:#26313d !important;
  border-color:#b9c1ca !important;
  box-shadow:none !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMain"] [data-baseweb="select"] *,
div[data-baseweb="select"] * {
  color:#26313d !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] svg,
div[data-baseweb="select"] svg {fill:#526273 !important;}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
[role="listbox"], [role="option"] {
  background-color:#e1e4e8 !important;
  color:#26313d !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background-color:#cbd2d9 !important;
  color:#1e293b !important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button {
  background:#cbd2d9 !important;
  border-color:#b9c1ca !important;
}
div[data-testid="stMetric"] {background:#f1f2f3;border:1px solid #d5d9de;padding:15px 17px;
border-radius:10px;box-shadow:none;}
/* Tombol prediksi mengikuti warna navy sidebar. */
[data-testid="stFormSubmitButton"] button,
[data-testid="stMain"] button[kind="primary"],
[data-testid="stMain"] div.stButton > button[kind="primary"] {
  border:1px solid #101c32 !important;
  border-radius:8px !important;
  background:#101c32 !important;
  min-height:44px;
  font-weight:600;
  color:#ffffff !important;
  box-shadow:none !important;
}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stMain"] button[kind="primary"]:hover {
  background:#263b57 !important;
  border-color:#263b57 !important;
}
[data-testid="stFormSubmitButton"] button p {color:#ffffff !important;}
.small-muted {color:#64748b;font-size:15.6px;}

/* Notifikasi custom: satu gaya netral, tanpa warna alert bawaan Streamlit. */
.notice {
  display:block;
  background:#dfe3e7;
  color:#303841 !important;
  border:1px solid #c7cdd3;
  border-left:4px solid #697586;
  border-radius:7px;
  padding:13px 15px;
  margin:10px 0;
  font-size:16.7px;
  line-height:1.5;
}
.notice * {color:#303841 !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Membaca dataset...")
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError("File Car Sales Public.csv tidak ditemukan. Letakkan CSV di folder yang sama dengan aplikasi.")
    try:
        data = pd.read_csv(DATA_PATH, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        data = pd.read_csv(DATA_PATH, encoding="cp1252", low_memory=False)

    data.columns = data.columns.astype(str).str.strip()
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    if TARGET not in data.columns:
        raise ValueError(f"Kolom target {TARGET} tidak ditemukan.")
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError("Kolom fitur tidak ditemukan: " + ", ".join(missing))
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    return data


def make_preprocessor():
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


@st.cache_resource(show_spinner="Melatih dan membandingkan model. Proses pertama dapat memerlukan waktu...")
def train_and_evaluate(data):
    modeling_data = data[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    X = modeling_data[FEATURES]
    y = modeling_data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidates = {
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=2),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, random_state=RANDOM_STATE,
            min_samples_leaf=2, n_jobs=-1
        ),
    }
    models = {}
    rows = []
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("regressor", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        rows.append({
            "Model": name,
            "MAE ($)": float(mean_absolute_error(y_test, predicted)),
            "RMSE ($)": float(np.sqrt(mean_squared_error(y_test, predicted))),
            "R²": float(r2_score(y_test, predicted)),
        })
        models[name] = pipeline

    comparison = pd.DataFrame(rows).sort_values("RMSE ($)").reset_index(drop=True)
    best_name = str(comparison.iloc[0]["Model"])
    best_model = models[best_name]
    joblib.dump(best_model, MODEL_PATH)

    category_options = {
        column: sorted(data[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    info = {
        "algorithm": best_name,
        "comparison": comparison.to_dict(orient="records"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(modeling_data)),
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "selection_metric": "RMSE",
        "categories": category_options,
    }
    with open(INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4, ensure_ascii=False)

    return {
        "models": models,
        "comparison": comparison,
        "best_name": best_name,
        "best_model": best_model,
        "info": info,
    }


def money(value):
    return "$" + format(value, ",.2f")


try:
    df = load_dataset()
    with open(INFO_PATH, "r", encoding="utf-8") as file:
        info = json.load(file)
    best_model = joblib.load(MODEL_PATH)
    comparison = pd.DataFrame(info["comparison"])
    best_name = info["algorithm"]
    results = {
        "best_model": best_model,
        "comparison": comparison,
        "best_name": best_name,
        "info": info,
    }
except Exception as error:
    st.error(f"Aplikasi tidak dapat memuat dataset atau model: {error}")
    st.stop()


with st.sidebar:
    st.markdown("## 🚘 AutoValue")
    st.caption("Car Price Intelligence")
    st.divider()
    # Navigasi menggunakan tombol biasa agar tidak muncul bullet/radio.
    pages = ["Dashboard", "Dataset & EDA", "Model Evaluation", "Prediksi Harga"]
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    for menu_page in pages:
        is_active = st.session_state["active_page"] == menu_page
        st.button(
            menu_page,
            key=f"nav_{menu_page}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=lambda selected=menu_page: st.session_state.update({"active_page": selected}),
        )

    page = st.session_state["active_page"]
    # Bagian informasi proyek dihilangkan agar sidebar hanya berisi navigasi.

descriptions = {
    "Dashboard": "Ringkasan proyek prediksi harga mobil dan hasil pemodelan.",
    "Dataset & EDA": "Pemeriksaan kualitas dataset dan eksplorasi pola data.",
    "Model Evaluation": "Perbandingan performa Decision Tree dan Random Forest.",
    "Prediksi Harga": "Estimasi harga mobil berdasarkan spesifikasi kendaraan.",
}
st.title(page)
st.caption(descriptions[page])

# HALAMAN 1: DASHBOARD
if page == "Dashboard":
    st.subheader("Ringkasan proyek")
    st.markdown(
        '<p class="section-note">Aplikasi Machine Learning untuk memperkirakan harga mobil berdasarkan karakteristik kendaraan.</p>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total baris dataset", f"{len(df):,}")
    c2.metric("Atribut dataset awal", str(ORIGINAL_ATTRIBUTE_COUNT))
    c3.metric("Fitur input pemodelan", str(len(FEATURES)))
    c4.metric("Model terpilih", best_name)
    st.caption(
        f"Dataset awal memiliki {ORIGINAL_ATTRIBUTE_COUNT} atribut. Setelah seleksi fitur, "
        f"{len(FEATURES)} fitur input dan 1 atribut target ({TARGET}) digunakan dalam pemodelan "
        f"({len(FEATURES) + 1} kolom)."
    )

    st.subheader("Tentang proyek")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("""
**Business problem**

Penentuan harga mobil dapat menjadi tidak konsisten jika hanya mengandalkan perkiraan manual. Aplikasi ini membantu memberikan estimasi harga berdasarkan pola yang dipelajari dari data penjualan mobil.

**Data problem**

Dataset Car Sales berisi catatan penjualan mobil. Tujuh fitur karakteristik kendaraan yang digunakan untuk memprediksi harga: Company, Model, Engine, Transmission, Color, Body Style, dan Dealer Region.
""")
    with right:
        st.markdown("#### Ringkasan pemodelan")
        st.write(f"**Algoritma terbaik:** {best_name}")
        st.write(f"**Data training:** {info['train_rows']:,} baris")
        st.write(f"**Data testing:** {info['test_rows']:,} baris")
        st.write("**Pembagian data:** 80% training dan 20% testing")
        st.write("**Metrik:** MAE, RMSE, dan R²")

    st.subheader("Performa model terpilih")
    best_row = comparison.loc[comparison["Model"] == best_name].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", money(best_row["MAE ($)"]))
    m2.metric("RMSE", money(best_row["RMSE ($)"]))
    m3.metric("R²", f"{best_row['R²']:.4f}")


# HALAMAN 2: DATASET DAN EDA
elif page == "Dataset & EDA":
    # Target Price ($) tetap digunakan secara internal untuk pelatihan model,
    # tetapi tidak ditampilkan pada halaman Dataset & EDA.
    eda_df = df[FEATURES].copy()

    st.subheader("Kualitas dataset")
    st.markdown(
        '<p class="section-note">Pemeriksaan dan eksplorasi ditampilkan untuk tujuh fitur karakteristik kendaraan.</p>',
        unsafe_allow_html=True,
    )
    total_missing = int(eda_df.isna().sum().sum())
    # Duplikat dihitung dari seluruh kolom, termasuk target, agar
    # transaksi dengan fitur sama tetapi harga berbeda tidak dianggap duplikat.
    duplicates = int(df.duplicated().sum())
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total data", f"{len(eda_df):,}")
    q2.metric("Jumlah fitur", str(eda_df.shape[1]))
    q3.metric("Missing values", f"{total_missing:,}")
    q4.metric("Baris duplikat", f"{duplicates:,}")

    quality = pd.DataFrame({
        "Kolom": eda_df.columns,
        "Tipe Data": [str(dtype) for dtype in eda_df.dtypes],
        "Missing Values": eda_df.isna().sum().values,
        "Missing (%)": (eda_df.isna().mean().values * 100).round(2),
        "Nilai Unik": eda_df.nunique(dropna=True).values,
    })
    st.markdown("#### Detail kualitas setiap fitur")
    st.dataframe(quality, width="stretch", hide_index=True)

    if total_missing:
        missing_message = (
            f"Ditemukan {total_missing} nilai kosong pada fitur: "
            + ", ".join(
                f"{column} ({int(count)})"
                for column, count in eda_df.isna().sum().items() if count > 0
            )
        )
    else:
        missing_message = "Tidak ditemukan missing values pada tujuh fitur kendaraan."

    duplicate_message = (
        "Tidak ditemukan baris duplikat identik pada seluruh kolom dataset."
        if duplicates == 0
        else f"Ditemukan {duplicates} baris duplikat identik pada seluruh kolom dataset."
    )
    st.markdown(
        f'<div class="notice">{missing_message}</div>'
        f'<div class="notice">{duplicate_message}</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Statistik deskriptif fitur")
    st.dataframe(eda_df.describe(include="all").T, width="stretch")

    st.subheader("Eksplorasi data")
    left, right = st.columns(2)
    with left:
        st.markdown("#### 10 merek dengan jumlah data terbanyak")
        company_counts = eda_df["Company"].value_counts().head(10).sort_values()
        st.bar_chart(company_counts, horizontal=True, width="stretch")
    with right:
        st.markdown("#### Distribusi body style")
        body_counts = eda_df["Body Style"].value_counts().sort_values()
        st.bar_chart(body_counts, horizontal=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Distribusi jenis transmisi")
        transmission_counts = eda_df["Transmission"].value_counts().sort_values()
        st.bar_chart(transmission_counts, horizontal=True, width="stretch")
    with right:
        st.markdown("#### 10 model mobil terbanyak")
        model_counts = eda_df["Model"].value_counts().head(10).sort_values()
        st.bar_chart(model_counts, horizontal=True, width="stretch")

    st.markdown("#### Pratinjau data fitur")
    st.dataframe(eda_df.head(10), width="stretch", hide_index=True)


# HALAMAN 3: EVALUASI MODEL
elif page == "Model Evaluation":
    st.subheader("Jenis masalah dan metrik evaluasi")
    st.info(
        "Proyek AutoValue merupakan masalah regresi karena model memprediksi nilai harga mobil "
        "dalam bentuk angka kontinu (Price ($)), bukan menentukan kelas atau kelompok data."
    )
    st.markdown(
        """
**Metrik yang digunakan untuk regresi:**
- **MAE (Mean Absolute Error):** rata-rata selisih absolut antara harga aktual dan harga prediksi. Semakin kecil, semakin baik.
- **RMSE (Root Mean Squared Error):** mengukur kesalahan prediksi dan memberi penalti lebih besar pada kesalahan yang jauh. Semakin kecil, semakin baik.
- **R? (Coefficient of Determination):** menunjukkan proporsi variasi harga pada data uji yang dapat dijelaskan model. Semakin mendekati 1, semakin baik.

**Mengapa bukan metrik klasifikasi atau clustering?** Accuracy, Precision, Recall, F1-score, dan Confusion Matrix digunakan untuk mengevaluasi klasifikasi, sedangkan Silhouette Score digunakan untuk clustering. Metrik tersebut tidak sesuai karena target AutoValue adalah angka harga mobil, bukan label kelas atau cluster.
        """
    )
    st.divider()
    st.subheader("Perbandingan algoritma")
    st.markdown(
        '<p class="section-note">Kedua algoritma dilatih dan diuji menggunakan pembagian data yang sama agar perbandingan lebih adil.</p>',
        unsafe_allow_html=True,
    )
    shown = comparison.copy()
    shown["MAE ($)"] = shown["MAE ($)"].map(money)
    shown["RMSE ($)"] = shown["RMSE ($)"].map(money)
    shown["R²"] = shown["R²"].map(lambda value: f"{value:.4f}")
    st.dataframe(shown, width="stretch", hide_index=True)

    st.markdown("#### Perbandingan MAE dan RMSE")
    st.bar_chart(comparison.set_index("Model")[["MAE ($)", "RMSE ($)"]], width="stretch")
    st.markdown("""
**Keterangan grafik:**

- **MAE (Mean Absolute Error):** rata-rata selisih antara harga sebenarnya dan harga hasil prediksi. Contohnya, MAE $4.485 berarti prediksi model rata-rata meleset sekitar $4.485. Semakin kecil MAE, semakin baik.
- **RMSE (Root Mean Squared Error):** ukuran kesalahan prediksi yang memberi penalti lebih besar pada kesalahan yang sangat jauh. Semakin kecil RMSE, semakin baik.
""")

    st.markdown("#### Perbandingan R²")
    st.bar_chart(comparison.set_index("Model")[["R²"]], width="stretch")
    st.markdown("""
**Keterangan grafik:**

- **R² (R-squared):** menunjukkan seberapa besar variasi harga mobil dalam data pengujian yang dapat dijelaskan oleh model. Nilainya umumnya mendekati 0 sampai 1; semakin mendekati 1, semakin baik kemampuan model menjelaskan variasi harga. Contohnya, R² 0,6368 berarti model menjelaskan sekitar 63,68% variasi harga pada data pengujian. Nilai ini bukan berarti akurasi prediksi sebesar 63,68%.
""")

    best_row = comparison.loc[comparison["Model"] == best_name].iloc[0]
    st.markdown(
        f'<div class="notice">Model terpilih: {best_name}. Pemilihan dilakukan berdasarkan RMSE paling rendah pada data testing.</div>',
        unsafe_allow_html=True,
    )
    a, b, c = st.columns(3)
    a.metric("MAE model terpilih", money(best_row["MAE ($)"]))
    b.metric("RMSE model terpilih", money(best_row["RMSE ($)"]))
    c.metric("R² model terpilih", f"{best_row['R²']:.4f}")

    st.markdown("#### Konfigurasi eksperimen")
    st.write(f"- Total data dengan target: {info['total_rows']:,}")
    st.write(f"- Data training: {info['train_rows']:,} (80%)")
    st.write(f"- Data testing: {info['test_rows']:,} (20%)")
    st.write(f"- Random state: {RANDOM_STATE}")
    st.write(f"- Jumlah fitur: {len(FEATURES)}")
    st.write("- Fitur: " + ", ".join(FEATURES))

    with st.expander("Detail preprocessing"):
        st.write("- Fitur kategorikal: imputasi modus (most frequent).")
        st.write("- Fitur kategorikal diubah menggunakan OneHotEncoder.")
        st.write("- StandardScaler tidak digunakan karena model berbasis pohon keputusan tidak memerlukan penskalaan fitur.")
        st.write("- Pipeline mempelajari preprocessing dari data training dan menerapkannya secara konsisten pada data testing serta input prediksi.")

# HALAMAN 4: PREDIKSI HARGA
elif page == "Prediksi Harga":
    st.subheader("Masukkan spesifikasi mobil")
    st.markdown(
        '<p class="section-note">Isi informasi kendaraan untuk mendapatkan estimasi harga berdasarkan model terbaik.</p>',
        unsafe_allow_html=True,
    )
    categories = info["categories"]
    with st.form("prediction_form"):
        st.markdown("#### Karakteristik kendaraan")
        col1, col2 = st.columns(2)
        with col1:
            company = st.selectbox("Company / Merek", categories["Company"], index=None, placeholder="Choose an option")
            model_name = st.selectbox("Model", categories["Model"], index=None, placeholder="Choose an option")
            engine = st.selectbox("Engine", categories["Engine"], index=None, placeholder="Choose an option")
            transmission = st.selectbox("Transmission", categories["Transmission"], index=None, placeholder="Choose an option")
        with col2:
            color = st.selectbox("Color", categories["Color"], index=None, placeholder="Choose an option")
            body_style = st.selectbox("Body Style", categories["Body Style"], index=None, placeholder="Choose an option")
            dealer_region = st.selectbox("Dealer Region", categories["Dealer_Region"], index=None, placeholder="Choose an option")
        submitted = st.form_submit_button("Prediksi Harga Mobil", type="primary", width="stretch")

    if submitted and any(value is None for value in (
        company, model_name, engine, transmission, color, body_style, dealer_region
    )):
        st.warning("Silakan pilih semua spesifikasi kendaraan terlebih dahulu.")
        submitted = False

    if submitted:
        input_data = pd.DataFrame([{
            "Company": company,
            "Model": model_name,
            "Engine": engine,
            "Transmission": transmission,
            "Color": color,
            "Body Style": body_style,
            "Dealer_Region": dealer_region,
        }], columns=FEATURES)
        try:
            prediction = float(results["best_model"].predict(input_data)[0])
            if not np.isfinite(prediction):
                raise ValueError("Model menghasilkan nilai yang tidak valid.")
            prediction = max(0.0, prediction)
            st.divider()
            st.success("Prediksi berhasil dilakukan.")
            st.metric("Estimasi Harga Mobil", money(prediction))
            st.caption(
                f"Prediksi menggunakan {best_name}. Hasil merupakan estimasi berdasarkan pola pada dataset, bukan jaminan harga jual aktual."
            )
            with st.expander("Lihat kembali spesifikasi yang dimasukkan"):
                st.dataframe(input_data, width="stretch", hide_index=True)
        except Exception as error:
            st.error(f"Prediksi gagal dilakukan: {error}")
