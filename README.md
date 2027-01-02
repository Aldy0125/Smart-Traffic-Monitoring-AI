# Pemantauan lalu lintas dengan AI

Proyek mata kuliah Teknik Visualisasi Interaktif ini menggunakan data simulasi untuk mempelajari kemacetan. Saya membuat data dengan Python agar menyerupai catatan sensor lalu lintas atau CCTV. Data tersebut belum berasal dari kamera jalan secara langsung.

## Pertanyaan yang dijawab

| Pertanyaan | Metode | Kolom hasil |
|---|---|---|
| Seberapa tinggi perkiraan kemacetan? | Regresi Random Forest | `predicted_congestion` |
| Pola kendaraan mana yang mirip? | Pengelompokan K-Means | `vehicle_cluster` |
| Pengamatan mana yang tidak biasa? | Isolation Forest | `anomaly_label` |
| Apa kategori kemacetan menurut aturan? | Aturan yang ditentukan dalam program | `congestion_level` |

## Data dan alur pengolahan

`raw_data.csv` memuat data mentah dengan nilai kosong, gangguan, dan pencilan. Hasil pembersihan masuk ke `clean_data.csv`. Setelah pelatihan, `final_traffic_data.csv` memuat data beserta keluaran model.

| Kelompok | Kolom |
|---|---|
| Waktu pencatatan | `timestamp`, `date`, `hour`, `day_name` |
| Lokasi, nama jalan, dan koordinat | `location_id`, `road_name`, `latitude`, `longitude` |
| Jumlah total, mobil, sepeda motor, bus, dan truk | `vehicle_count`, `car_count`, `motorcycle_count`, `bus_count`, `truck_count` |
| Kecepatan rata-rata, persentase penggunaan jalan, cuaca, dan kepadatan | `average_speed`, `road_occupancy`, `weather_condition`, `traffic_density` |
| Kategori prediksi, arti kelompok, dan skor anomali | `predicted_congestion_level`, `cluster_interpretation`, `anomaly_score` |

## Struktur proyek

```text
Smart-Traffic-Monitoring-AI/
│
├── dataset/
│   ├── raw_data.csv
│   ├── clean_data.csv
│   └── final_traffic_data.csv
│
├── data_pipeline/
│   ├── generate_dummy_traffic_data.py
│   └── preprocessing.py
│
├── ai_model/
│   ├── train_model.py
│   ├── prediction_model.pkl
│   ├── clustering_model.pkl
│   ├── anomaly_model.pkl
│   ├── scaler.pkl
│   └── model_summary.txt
│
├── dashboard/
│   ├── looker_dashboard_link.txt
│   └── dashboard_documentation.md
│
├── backend/
│   ├── app.py
│   └── requirements.txt
│
├── paper/
├── presentation/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Menyiapkan proyek

Gunakan Git untuk menyalin repositori. Buat lingkungan virtual Python, aktifkan di PowerShell, lalu pasang pustaka seperti pandas, NumPy, scikit-learn, Joblib, dan Flask.

```bash
git clone https://github.com/Aldy0125/Smart-Traffic-Monitoring-AI.git
cd Smart-Traffic-Monitoring-AI
```

```bash
python -m venv venv
```

```bash
.\venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

## Membuat dan membersihkan data

Masuk ke folder pengolahan dan jalankan program pembuat data.

```bash
cd data_pipeline
```

```bash
python generate_dummy_traffic_data.py
```

Berkas yang dihasilkan

```text
dataset/raw_data.csv
```

Masih di folder `data_pipeline`, jalankan pembersihan dan periksa hasilnya.

```bash
python preprocessing.py
```

```text
dataset/clean_data.csv
```

Pembersihan mengganti nilai numerik kosong, tidak terbaca, atau tak berhingga dengan median nilai berhingga pada kolom yang sama. Jika sebuah kolom numerik yang dibutuhkan tidak memiliki nilai valid, proses berhenti sebelum menulis ulang CSV hasil. Jumlah kendaraan total dihitung dari empat jenis kendaraan yang telah dibersihkan, bukan dari kolom total mentah.

## Melatih model

Masuk ke folder model dan jalankan pelatihan.

```bash
cd ../ai_model
```

```bash
python train_model.py
```

Berkas keluaran

```text
dataset/final_traffic_data.csv

ai_model/prediction_model.pkl
ai_model/clustering_model.pkl
ai_model/anomaly_model.pkl
ai_model/scaler.pkl
ai_model/model_summary.txt
```

### Hasil percobaan pada data simulasi

Dalam [ringkasan pelatihan](ai_model/model_summary.txt), model regresi memperkirakan kepadatan lalu lintas (`traffic_density`). K-Means membagi pengamatan menjadi empat kelompok. Skor siluet mengukur pemisahan kelompok, sedangkan MAE dan RMSE mengukur kesalahan prediksi kepadatan.

| Model | Hasil |
|---|---|
| Random Forest | Rata-rata galat absolut (MAE) 1,08, akar rata-rata kuadrat galat (RMSE) 2,46, dan R² 1,00 setelah pembulatan |
| K-Means | Skor siluet 0,38 untuk pemisahan kelompok |
| Isolation Forest | 50 pengamatan ditandai sebagai anomali (5,00%) |

Nilai R² yang ditampilkan tetap perlu dibaca bersama MAE dan RMSE. Kedua ukuran galat menunjukkan masih ada selisih antara prediksi dan nilai acuan.

## Menjalankan API Flask

Masuk ke folder layanan, jalankan Flask, lalu buka alamat yang ditampilkan.

```bash
cd ../backend
```

```bash
python app.py
```

```text
http://127.0.0.1:5000
```

| Rute | Fungsi |
|---|---|
| `/` | Informasi layanan |
| `/api/data/raw` | Data mentah |
| `/api/data/clean` | Data bersih |
| `/api/data/final` | Data beserta hasil model |
| `/api/summary` | Ringkasan lalu lintas |
| `/api/prediction` | Prediksi kemacetan |
| `/api/anomaly` | Hasil deteksi anomali |
| `/api/clustering` | Pengelompokan kendaraan |
| `/api/visualization` | Ringkasan untuk grafik |

Array `data` dalam respons API dibatasi hingga 100 catatan. Nilai sensor yang hilang atau tidak terbatas (`NaN`, `+Infinity`, dan `-Infinity`) disajikan sebagai `null` dalam JSON agar dapat dibaca parser JSON standar tanpa mengubah CSV sumber.

Pada `/api/summary`, agregat numerik mengabaikan pembacaan yang tidak valid atau tidak terbatas. Jika tidak ada pengamatan yang valid, rata-rata dan nama jalan dengan kemacetan tertinggi bernilai `null`; jumlah kendaraan dan anomali pada dataset kosong bernilai 0.

Untuk menjalankan tes regresi API dan preprocessing tanpa server atau layanan eksternal, dari direktori utama repositori jalankan:

```bash
python -m unittest discover -s tests -v
```

Contoh permintaan ringkasan dan responsnya

```text
http://127.0.0.1:5000/api/summary
```

```json
{
  "status": "success",
  "summary": {
    "average_predicted_congestion": 69.24,
    "average_speed": 35.67,
    "most_congested_road": "Jl. Sisingamangaraja",
    "total_anomaly": 50,
    "total_vehicles": 102112
  }
}
```

## Membaca dasbor

Looker Studio membaca data melalui Google Sheets. Pilih tanggal, nama jalan, dan kondisi cuaca. Bandingkan jumlah kendaraan, kecepatan rata-rata, tingkat kemacetan rata-rata, dan jumlah anomali.

Grafik garis menampilkan perubahan volume kendaraan. Grafik batang dan donat membandingkan jenis dan proporsi kendaraan per jalan. Diagram pencar memperlihatkan hubungan kecepatan dengan jumlah kendaraan. Peta kemacetan dan tabel peringatan membantu menelusuri lokasi yang perlu diperiksa.

Lokasi tautan dan dokumentasi dasbor

```text
dashboard/looker_dashboard_link.txt
```

```text
dashboard/dashboard_documentation.md
```

Alamat Looker Studio

```text
https://datastudio.google.com/u/0/reporting/82e0164a-5bed-4bd9-a4ab-ec3016332d6b/page/e1nxF/edit
```

## Status dan pengembangan berikutnya

Pembuatan data, pembersihan, pelatihan, dasbor, API Flask, dan dokumentasi sudah selesai untuk versi simulasi. API dapat menyajikan data akhir sebagai JSON untuk integrasi berikutnya.

Rencana selanjutnya mencakup pengujian dengan CCTV, sensor IoT atau API lalu lintas, penyimpanan di basis data, pembaruan berkala, pelatihan dengan data lapangan, pemberitahuan berbasis peta, serta penerapan Flask dan antarmuka web di layanan awan.

**Aldy Putra Manurung**  
Mahasiswa Teknik Elektro, Institut Teknologi Del
