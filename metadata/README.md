# TomatLab · Pembelajaran Mesin

**Dino Ibnu Zein · Marcellio Maulana Cholik**  
Informatika, Universitas Muhammadiyah Malang

Aplikasi Streamlit ini mengklasifikasikan foto daun tomat ke dalam sepuluh kelas dan menampilkan lima foto terdekat. Model dan galeri sudah termasuk dalam paket. Aplikasi dapat dijalankan tanpa Colab dan tanpa pelatihan tambahan.

## Menjalankan di Windows

1. Ekstrak ZIP utama. Biarkan `data/assets/images.zip` tetap berbentuk ZIP.
2. Gunakan Python 3.12 64-bit dan klik dua kali `Jalankan_Windows.bat`. Saat dijalankan pertama kali, skrip membuat lingkungan `.venv` lalu mengunduh dependensi. Biarkan terminal terbuka saat memakai web.
3. Jika browser belum terbuka, kunjungi alamat lokal yang ditampilkan Streamlit. Hentikan aplikasi dengan Ctrl+C di terminal.

Untuk menjalankan secara manual di PowerShell, buka terminal di folder utama capsule.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment\requirements.txt
Set-Location code
..\.venv\Scripts\python.exe -m streamlit run app.py
```

## Streamlit Community Cloud

Struktur repositori mengikuti capsule Code Ocean: sumber aplikasi berada di `code/`, input dan model di `data/`, keluaran eksperimen di `results/`, dependensi di `environment/`, dan dokumentasi di `metadata/`. Jangan sertakan `.venv/`. Untuk Streamlit Community Cloud, pilih file utama `code/app.py` dan gunakan Python 3.12.

## Demo

- Gunakan salah satu dari 150 foto uji atau unggah JPG, PNG, atau WebP. Foto yang diunggah diproses di server aplikasi. Kode aplikasi tidak menulis unggahan pengguna ke disk.
- Pilihan awal M2 mengikuti demo di notebook. Foto 0000 juga mengikuti kueri pertama notebook. Jika hasilnya berbeda dari label, aplikasi menampilkan keduanya.
- Pilih M1, M2, atau M3 untuk melihat perubahan prediksi dan urutan lima foto pada kueri yang sama. Nilai softmax untuk satu foto berbeda dari akurasi pada seluruh data uji.
- Gunakan **Bandingkan** untuk melihat tiga prediksi dan tiga susunan galeri pada foto yang sama. Di **Analisis**, pilih peringkat untuk memperbesar satu pasangan foto atau unduh urutan hasil dalam CSV.
- **Penelitian** membedakan hasil model website dan angka dari artikel awal. Bagian hasil per kelas menyediakan unduhan CSV untuk 150 foto uji setiap model.
- Foto uji memakai hasil ketiga model yang sudah dihitung dan disimpan di `data/assets/*_test.npz`. Unggahan diproses langsung dengan model yang dipilih. Saat pertama kali mengunggah, tunggu hingga TensorFlow memuat bobot. Batas foto diam adalah 12 MB dan 18 megapiksel.

## Model

- M1 menggunakan MobileNetV2 dengan backbone ImageNet beku dan Global Average Pooling.
- M2 menggunakan Global Average Pooling dan fine-tuning pada blok akhir.
- M3 menggunakan Generalized Mean Pooling dengan parameter yang dipelajari serta fine-tuning pada blok akhir.

Berikut cara memuat model dari folder `code/`. Impor `core.gem` untuk mendaftarkan layer khusus M3.

```python
import tensorflow as tf
from core import gem
import json
from pathlib import Path

kelas = json.loads(Path("../data/models/class_names.json").read_text())
model = tf.keras.models.load_model("../data/models/MobileNetV2_M3_S1.keras", compile=False)
```

Model menerima citra RGB 224 × 224 yang sudah diproses dengan `tf.keras.applications.mobilenet_v2.preprocess_input`. Implementasi lengkap ada di `code/core/engine.py`. Layer `embedding_1280` menghasilkan 1.280 fitur. Aplikasi menormalisasi vektor dengan norma L2 dan mengurutkan kemiripan kosinus terhadap 700 citra latih tanpa filter kelas. Bobot dan indeks setiap model harus digunakan berpasangan.

## Asal data dan hasil

Ketiga model dilatih dari notebook `code/Machine_learning_Final_Pro.ipynb`. Bobot lama di Google Drive tidak disertakan. Pelatihan menggunakan TensorFlow, seed 42, batch 32, dan batas lima epoch pada mode pilot.

Dataset [Project AgML, tomato_leaf_disease](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease/tree/76a2f52138563e7b68ccda4d9de02e43c7fe0c94) berlisensi CC0-1.0. Subset 1.000 foto terdiri dari 700 latih, 150 validasi, dan 150 uji. Identitas audit data `6f6f39bb72043ebb` dan konfigurasi eksperimen `6a5e387463b5bafdf805` cocok dengan catatan notebook. Hasil pelatihan ulang dapat berbeda. Gunakan hasil ini untuk demo pembelajaran. Generalisasi ke kondisi lapangan belum diuji.

Folder `results/metrics/` memuat hasil pelatihan ulang, log setiap tahap, pembagian data, serta prediksi dan peringkat per kueri. Angka di bawah berasal dari 150 kueri uji.

| Model | Akurasi | Macro F1 | Precision@5 | Macro mAP@5 |
|---|---:|---:|---:|---:|
| M1 | 78,00% | 77,61% | 56,53% | 50,22% |
| M2 | 75,33% | 75,08% | 60,80% | 55,33% |
| M3 | 72,67% | 72,89% | 60,27% | 53,55% |
