# AutoValue — Prediksi Harga Mobil

Aplikasi Streamlit untuk memperkirakan harga mobil (Price ($)) berdasarkan karakteristik kendaraan menggunakan dataset Car Sales.

## Fitur aplikasi

Aplikasi memiliki empat halaman:
1. **Dashboard** — ringkasan proyek, dataset, dan performa model terpilih.
2. **Dataset & EDA** — kualitas dataset, missing values, duplikasi, statistik deskriptif, dan visualisasi.
3. **Model Evaluation** — perbandingan Decision Tree Regressor dan Random Forest Regressor.
4. **Prediksi Harga** — input karakteristik kendaraan dan estimasi harga menggunakan model terpilih.

## Dataset dan kualitas data

Dataset mentah terdiri dari 23.906 baris dan 16 kolom. Untuk repository publik, aplikasi menggunakan `Car Sales Public.csv` yang telah disanitasi menjadi 8 kolom: tujuh fitur karakteristik kendaraan dan target `Price ($)`.

Tujuh fitur yang digunakan:
- Company
- Model
- Engine
- Transmission
- Color
- Body Style
- Dealer_Region

Target prediksi: `Price ($)`.

Kolom Annual Income, identitas pelanggan dan dealer, serta Gender tidak digunakan dalam pemodelan. File `Car Sales.csv` asli tetap disimpan secara lokal dan tidak diunggah ke repository publik. Dataset publik juga tidak menyertakan data pribadi pelanggan.

## Algoritma dan preprocessing

Dua algoritma dibandingkan:
- DecisionTreeRegressor
- RandomForestRegressor

Keduanya menggunakan pembagian data 80% training dan 20% testing dengan `random_state=42`. Model dipilih berdasarkan RMSE paling rendah pada data testing.

Pipeline preprocessing:
- Fitur kategorikal ditangani dengan imputasi modus (`most_frequent`).
- Fitur kategorikal diubah menggunakan `OneHotEncoder(handle_unknown="ignore")`.
- StandardScaler tidak digunakan karena algoritma berbasis pohon keputusan tidak memerlukan penskalaan fitur.

Model terbaik beserta preprocessing disimpan ke `model_car_price.pkl` menggunakan Joblib. Ringkasan hasil evaluasi disimpan ke `model_info.json`.

## Hasil evaluasi

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $4,376.89 | $8,353.87 | 0.6703 |
| Decision Tree | $4,351.91 | $8,451.12 | 0.6626 |

Random Forest terpilih karena menghasilkan RMSE paling rendah pada data testing.

## Menjalankan aplikasi secara lokal

1. Buka terminal pada folder proyek.
2. Instal dependensi:

   `pip install -r requirements.txt`

3. Jalankan:

   `streamlit run car_sales_app.py`

Pastikan `Car Sales Public.csv`, `model_car_price.pkl`, dan `model_info.json` tersedia di folder yang sama dengan `car_sales_app.py`.

## Deployment ke Streamlit Community Cloud

Aplikasi dideploy melalui repository GitHub publik `muhawis/uas-prediksi-harga-mobil` pada branch `main`, dengan file utama `car_sales_app.py`.

Aplikasi memuat pipeline model dari `model_car_price.pkl` dan ringkasan evaluasi dari `model_info.json`. Model tidak perlu dilatih ulang setiap kali aplikasi dibuka.

## File utama

- `car_sales_app.py` — aplikasi Streamlit, EDA, evaluasi, dan prediksi.
- `Car Sales Public.csv` — dataset publik yang telah disanitasi; berisi tujuh fitur kendaraan dan target.
- `Car Sales.csv` — dataset mentah lokal, tidak diunggah ke repository publik.
- `model_car_price.pkl` — pipeline model hasil pelatihan.
- `model_info.json` — ringkasan konfigurasi dan hasil evaluasi.
- `requirements.txt` — versi library.
- `README.md` — dokumentasi proyek.

## Versi library yang digunakan saat pengujian lokal

- Python: 3.13.0
- Streamlit: 1.68.0
- pandas: 2.3.3
- scikit-learn: 1.8.0
- joblib: 1.5.3
