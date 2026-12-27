# AutoValue — Prediksi Harga Mobil

Aplikasi Streamlit untuk memperkirakan harga mobil (Price ($)) menggunakan dataset Car Sales.

## Fitur aplikasi

Aplikasi memiliki empat halaman:
1. **Dashboard** — ringkasan proyek, dataset, dan performa model terpilih.
2. **Dataset & EDA** — kualitas dataset, missing values, duplikasi, statistik deskriptif, dan visualisasi.
3. **Model Evaluation** — perbandingan Decision Tree Regressor dan Random Forest Regressor.
4. **Prediksi Harga** — input spesifikasi kendaraan dan estimasi harga menggunakan model terpilih.

## Dataset dan kualitas data

Dataset mentah terdiri dari 23.906 baris dan 16 kolom. Pemeriksaan awal menemukan 1 missing value pada Customer Name dan 0 baris duplikat. Untuk repository publik, aplikasi menggunakan Car Sales Public.csv yang sudah disanitasi menjadi 9 kolom: delapan fitur pemodelan dan target Price ($). Dataset publik ini tidak memiliki missing value.

Kolom identitas pelanggan dan dealer serta Gender tidak digunakan sebagai fitur prediksi. Delapan fitur yang digunakan:
- Annual Income
- Company
- Model
- Engine
- Transmission
- Color
- Body Style
- Dealer_Region

Target prediksi: Price ($).

**Privasi:** file Car Sales.csv asli tetap disimpan lokal dan tidak diunggah. Dataset publik menghapus Car_id, Date, Customer Name, Gender, Dealer_Name, Dealer_No, dan Phone. Dengan demikian, data pribadi pelanggan maupun atribut Gender tidak disertakan.

## Algoritma dan preprocessing

Dua algoritma dibandingkan:
- DecisionTreeRegressor
- RandomForestRegressor

Keduanya menggunakan pembagian data 80% training dan 20% testing dengan random_state=42. Model dipilih berdasarkan RMSE paling rendah pada data testing.

Pipeline preprocessing:
- Fitur numerik Annual Income: imputasi median.
- Fitur kategorikal: imputasi modus dan OneHotEncoder(handle_unknown="ignore").
- StandardScaler tidak digunakan karena algoritma berbasis pohon keputusan tidak memerlukan penskalaan fitur.

Model terbaik beserta preprocessing disimpan ke model_car_price.pkl menggunakan joblib. Ringkasan hasil disimpan ke model_info.json.

## Hasil evaluasi

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $4,485.01 | $8,767.61 | 0.6368 |
| Decision Tree | $4,665.86 | $10,295.61 | 0.4992 |

Random Forest terpilih karena menghasilkan RMSE yang lebih rendah pada data testing.

## Menjalankan aplikasi secara lokal

1. Buka terminal pada folder proyek.
2. Buat virtual environment jika diperlukan.
3. Instal dependensi:

   `pip install -r requirements.txt`

4. Jalankan:

   `streamlit run car_sales_app.py`

File Car Sales Public.csv harus tersedia di folder yang sama dengan car_sales_app.py. Model dilatih otomatis saat aplikasi pertama kali dijalankan.

## Deployment ke Streamlit Community Cloud

1. Unggah isi folder proyek ke repository GitHub publik.
2. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
3. Pilih repository muhawis/uas-prediksi-harga-mobil, branch main, dan file utama car_sales_app.py.
4. Pilih Deploy. Streamlit akan memasang dependensi dari requirements.txt.
5. Setelah status aplikasi menjadi Running, gunakan URL aplikasi yang diberikan Streamlit.

Aplikasi memuat pipeline model yang sudah dilatih dari model_car_price.pkl dan ringkasan evaluasi dari model_info.json. Model tidak perlu dilatih ulang setiap kali aplikasi dibuka. Dataset publik yang disertakan hanya berisi fitur pemodelan dan target.

## File utama

- car_sales_app.py — aplikasi Streamlit, EDA, evaluasi, dan prediksi.
- Car Sales Public.csv — dataset publik yang telah disanitasi; hanya berisi delapan fitur pemodelan dan target.
- Car Sales.csv — dataset mentah lokal, tidak diunggah ke repository publik.
- model_car_price.pkl dan model_info.json — file hasil pelatihan yang dibuat otomatis saat aplikasi berjalan; tidak perlu diunggah ke GitHub.
- requirements.txt — versi library.
- README.md — dokumentasi proyek.

## Versi library yang digunakan saat pengujian lokal

- Python: 3.13.0
- Streamlit: 1.68.0
- pandas: 2.3.3
- scikit-learn: 1.8.0
- joblib: 1.5.3

Versi tersebut dicantumkan pada requirements.txt agar lingkungan deployment menggunakan versi yang sama dengan lingkungan saat pipeline model dibuat.

[executed on device: WIN-2S1L8FQN0JC (5dcd91c3-2728-43a5-81a1-d38ddd041737)]