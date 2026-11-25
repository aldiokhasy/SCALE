# SCALE — Sistem Chatbot Akademik & Layanan Edukasi

**SCALE** adalah asisten virtual akademik berbasis WhatsApp untuk mahasiswa **Program Studi S1 Teknik Informatika, Universitas Negeri Surabaya (UNESA)**. 

Sistem ini dirancang menggunakan pendekatan **Arsitektur Hybrid** yang menggabungkan **Kecerdasan Buatan (*Artificial Neural Network*)** untuk memahami pertanyaan layanan akademik umum serta **Pencarian Database Terstruktur (CSV)** untuk menyajikan data personal Dosen Pembimbing Akademik (DPA) secara akurat dan *real-time* 

## Fitur Utama

1. **🗓️ Informasi Jadwal Kuliah & Ruangan**
   * Menampilkan jadwal perkuliahan Semester 3 lengkap beserta hari, jam, dan kode ruangan gedung kuliah.
   * Mendukung pencarian spesifik per mata kuliah (contoh: *"jadwal kecerdasan buatan"*, *"ruang kuliah jarkom"*).
2. **📅 Kalender Akademik UNESA 2025/2026**
   * Informasi tanggal penting Semester Gasal dan Genap (masa perkuliahan, Penilaian Formatif/UTS, Penilaian Sumatif/UAS, Minggu Tenang, Libur Hari Raya, hingga Entry Nilai).
3. **💳 Informasi Administrasi, KRS & UKT**
   * Jadwal pembayaran SPP/UKT, masa kepenasihatan & pengisian KRS, pengajuan cuti kuliah, serta batas akhir ujian Tugas Akhir/Skripsi.
4. **🎓 Alur & Syarat Seminar Proposal (Sempro)**
   * Panduan lengkap prosedur pendaftaran Sempro (unggah berkas Sipintar, pengumpulan *hardfile* ke TU, pengisian Google Form, hingga penetapan penguji).
5. **🏢 Kontak Prodi & Daftar Ruangan**
   * Informasi kontak resmi S1 Teknik Informatika UNESA (`s1-ti@unesa.ac.id` / `+6231-8280009`) beserta daftar ruangan kelas.
6. **👨‍🏫 Pencarian Dosen Pembimbing Akademik (DPA)**
   * Mahasiswa cukup mengetik **Nama Lengkap** atau **NIM** untuk mendapatkan informasi Kelas dan Dosen Wali secara otomatis dari basis data 252 mahasiswa S1 TI angkatan 2025.


## Arsitektur Sistem (*Hybrid AI + Database*)

```text
[ Pengguna WhatsApp ]
         │
         ▼
[ Fonnte WhatsApp API ] ──(Webhook POST /whatsapp)──► [ Flask Server (app_wa.py) ]
                                                               │
                                    ┌──────────────────────────┴──────────────────────────┐
                                    ▼                                                     ▼
                    [ Pencarian Database CSV ]                            [ Model AI (Neural Network) ]
                    • Cek NIM / Nama di data_dpa.csv                      • Preprocessing & Stemming (Sastrawi)
                    • Mengembalikan Kelas & Dosen Wali                    • Ekstraksi Fitur (Bag of Words)
                                                                          • Klasifikasi Intent (MLPClassifier)

```

```## Struktur Direktori Proyek
SCALE/
├── app_wa.py                   # Server utama Flask, logika Hybrid (AI + CSV), & integrasi Fonnte
├── train.py                    # Skrip pelatihan model Neural Network & generator grafik akurasi
├── intents.json                # Dataset pola pertanyaan (patterns) dan jawaban (responses)
├── data_dpa.csv                # Basis data pembagian kelas & Dosen Wali mahasiswa S1 TI 2025
├── model_scale.pkl             # Model AI hasil pelatihan (MLPClassifier)
├── words.pkl                   # Kamus kosakata hasil tokenisasi & stemming
├── classes.pkl                 # Daftar label kategori (intent)
├── grafik_training_scale.png   # Grafik evaluasi performa & akurasi pelatihan model
├── requirements.txt            # Daftar pustaka Python untuk kebutuhan deployment
└── README.md                   # Dokumentasi proyek
```

## TEKNOLOGI YANG DIGUNAKAN

1. Bahasa Pemrograman
• Python 3: Bahasa pemrograman utama untuk pemrosesan data, pelatihan model kecerdasan buatan (AI), serta backend server chatbot.

2. Artificial Intelligence & Natural Language Processing (NLP)
• Scikit-Learn (MLPClassifier): Pustaka machine learning untuk membangun dan melatih model Jaringan Saraf Tiruan (Multi-Layer Perceptron) dalam mengklasifikasikan maksud pertanyaan (intent).
• PySastrawi: Pustaka pemrosesan bahasa alami (NLP) khusus Bahasa Indonesia untuk melakukan stemming (mengubah kata berimbuhan menjadi kata dasar).
• NumPy: Pustaka komputasi numerik untuk mengelola array dan vektor fitur teks (Bag of Words).

3. Manajemen & Pengolahan Data
• Pandas: Pustaka analisis data untuk membaca, membersihkan, dan melakukan pencarian cepat terhadap basis data mahasiswa dan Dosen Pembimbing Akademik (data_dpa.csv).
• JSON (JavaScript Object Notation): Format penyimpanan dataset pola pertanyaan dan respons akademik (intents.json).
• Pickle: Modul serialisasi Python untuk menyimpan dan memuat ulang model AI yang telah dilatih (model_scale.pkl, words.pkl, classes.pkl).

4. Backend Server & Integrasi WhatsApp
• Flask: Micro web framework Python untuk membangun layanan API dan menerima webhook pesan masuk secara real-time.
• Gunicorn: WSGI HTTP Server berbasis Python untuk menjalankan aplikasi Flask secara stabil di lingkungan produksi (cloud).
• Requests: Pustaka HTTP Python untuk mengirimkan balasan pesan otomatis ke server WhatsApp.
• Fonnte API: Layanan WhatsApp Gateway untuk menghubungkan nomor WhatsApp bot dengan server backend melalui webhook.

5. Cloud Hosting & Version Control
• GitHub: Platform manajemen kode sumber (version control) untuk menyimpan dan mengelola pembaruan proyek.
• Render.com: Layanan cloud hosting untuk mendeploy server Flask agar chatbot dapat diakses secara online 24/7 tanpa bergantung pada perangkat lokal.

## Setup lokal (tim)

```bash
# 1. Unduh repository dan masuk ke folder proyek
git clone https://github.com/aldiokhasy/SCALE.git
cd SCALE

# 2. Instal seluruh library yang dibutuhkan
pip install -r requirements.txt

# 3. Konfigurasi Token Fonnte
# Buka file app_wa.py, lalu isi token perangkat pada variabel FONNTE_TOKEN

# 4. Jalankan server lokal Flask
python app_wa.py
