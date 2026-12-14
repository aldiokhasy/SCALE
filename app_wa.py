import json
import random
import pickle
import re
import csv
import numpy as np
import pandas as pd
import requests
from flask import Flask, request, jsonify
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

app = Flask(__name__)

# --- 1. KONFIGURASI FONNTE ---
FONNTE_TOKEN = "mgEkscMtrxQ8WwaVuuiz"  # <-- JANGAN LUPA GANTI DENGAN TOKEN ASLI KAMU!

# --- 2. MUAT MODEL AI & DATASET INTENTS ---
model = pickle.load(open('model_scale.pkl', 'rb'))
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

with open('intents.json', 'r', encoding='utf-8') as file:
    intents = json.load(file)

factory = StemmerFactory()
stemmer = factory.create_stemmer()

# --- 3. MUAT DATABASE MAHASISWA & DPA (CSV) ---
df_dpa = pd.read_csv('data_dpa.csv', skiprows=3)
df_dpa.columns = df_dpa.columns.str.strip()
df_dpa['NIM'] = df_dpa['NIM'].astype(str).str.strip()
df_dpa['NAMA_CLEAN'] = df_dpa['NAMA LENGKAP'].astype(str).str.strip().str.lower()

# --- 4. MUAT DATABASE KONTAK DOSEN (CSV) ---
dosen_dict = {}
with open('kontak_dosen.csv', 'r', encoding='utf-8-sig', newline='') as f:
    sample = f.read(1024)
    f.seek(0)
    pemisah = ';' if sample.count(';') >= sample.count(',') else ','
    reader = csv.reader(f, delimiter=pemisah)

    for parts in reader:
        parts = [p.replace('\n', ' ').replace('"', '').strip() for p in parts]
        if len(parts) >= 3 and parts[1] and 'NAMA' not in parts[1].upper():
            nama = re.sub(r'\s+', ' ', parts[1]).strip()
            email = parts[2].strip()
            ket = ', '.join([p for p in parts[3:] if p]).strip() or '-'
            nama_clean = nama.lower()

            # Jika dosen yang sama muncul lebih dari 1 baris, gabungkan keterangannya
            if nama_clean in dosen_dict:
                if ket != '-' and ket not in dosen_dict[nama_clean]['KETERANGAN']:
                    dosen_dict[nama_clean]['KETERANGAN'] += f" & {ket}"
                if dosen_dict[nama_clean]['EMAIL'] in ('', '-') and email:
                    dosen_dict[nama_clean]['EMAIL'] = email
            else:
                dosen_dict[nama_clean] = {
                    'NO': str(len(dosen_dict) + 1),
                    'NAMA DOSEN': nama,
                    'EMAIL': email,
                    'KETERANGAN': ket,
                    'NAMA_CLEAN': nama_clean
                }

df_dosen = pd.DataFrame(list(dosen_dict.values()))


def format_kartu_dosen(row):
    email = row['EMAIL'] if row['EMAIL'] else "-"
    ket = row['KETERANGAN'] if row['KETERANGAN'] else "-"
    return (
        "📧 *CONTACT PERSON & EMAIL DOSEN*\n\n"
        f"• *Nama:* {row['NAMA DOSEN']}\n"
        f"• *Email:* {email}\n"
        f"• *Keterangan:* {ket}"
    )


def cari_kontak_dosen(pesan):
    teks = pesan.strip().lower()

    kata_pemicu = {"kontak", "cp", "email", "nomor", "wa", "dosen", "pak", "bu", "bapak", "ibu"}
    kata_list = re.findall(r'\w+', teks)

    # Buang kata-kata umum/sapaan agar tersisa inti nama dosen saja
    stop_words = {
        "kontak", "cp", "email", "nomor", "wa", "cari", "dosen",
        "pak", "bu", "bapak", "ibu", "minta", "info", "alamat", "nya"
    }
    kata_kunci = [k for k in kata_list if k not in stop_words and len(k) >= 3]

    if not kata_kunci:
        return None

    kata_umum = {"jadwal", "kuliah", "menu", "admin", "prodi", "skripsi", "sempro", "ukt", "krs"}
    if len(kata_kunci) == 1 and kata_kunci[0] in kata_umum:
        return None

    # Jika user mengetik >= 2 kata tanpa kata pemicu dosen (misal nama lengkap mahasiswa DPA),
    # lewati pencarian dosen agar dicek ke database DPA terlebih dahulu
    ada_pemicu = any(k in kata_pemicu for k in kata_list)
    if not ada_pemicu and len(kata_kunci) >= 2:
        cek_dpa = df_dpa['NAMA_CLEAN'].str.contains(re.escape(" ".join(kata_kunci)), na=False).any()
        if cek_dpa:
            return None

    mask = pd.Series(True, index=df_dosen.index)
    for kata in kata_kunci:
        mask = mask & df_dosen['NAMA_CLEAN'].str.contains(re.escape(kata), na=False)
    hasil = df_dosen[mask]

    if len(hasil) == 1:
        return format_kartu_dosen(hasil.iloc[0])
    elif 1 < len(hasil) <= 5:
        daftar = "\n".join([f"• *{r['NAMA DOSEN']}*" for _, r in hasil.iterrows()])
        return (
            f"🔍 Ditemukan beberapa dosen dengan nama tersebut:\n\n{daftar}\n\n"
            "_Silakan ketik nama dosen yang lebih lengkap untuk melihat detail kontak._"
        )

    return None


def cari_data_dpa(pesan):
    teks = pesan.strip().lower()
    teks = re.sub(r'^(cek\s+dpa|cek\s+dosen\s+wali|dpa|nama)\s*[:\-]?\s*', '', teks).strip()

    if len(teks) < 3:
        return None

    # A. Cek berdasarkan NIM persis (misal: 25051204238)
    if teks.isdigit():
        hasil = df_dpa[df_dpa['NIM'] == teks]
        if len(hasil) == 1:
            row = hasil.iloc[0]
            return format_kartu_dpa(row)
        return None

    # B. Cek berdasarkan Nama Lengkap persis
    hasil_exact = df_dpa[df_dpa['NAMA_CLEAN'] == teks]
    if len(hasil_exact) == 1:
        return format_kartu_dpa(hasil_exact.iloc[0])

    # C. Cek berdasarkan potongan nama
    kata_kunci = teks.split()
    if len(kata_kunci) >= 2:
        mask = pd.Series(True, index=df_dpa.index)
        for kata in kata_kunci:
            mask = mask & df_dpa['NAMA_CLEAN'].str.contains(re.escape(kata), na=False)
        hasil_parsial = df_dpa[mask]

        if len(hasil_parsial) == 1:
            return format_kartu_dpa(hasil_parsial.iloc[0])
        elif 1 < len(hasil_parsial) <= 5:
            daftar = "\n".join([f"• *{r['NAMA LENGKAP']}* ({r['NIM']})" for _, r in hasil_parsial.iterrows()])
            return (
                f"🔍 Ditemukan beberapa mahasiswa dengan nama tersebut:\n\n{daftar}\n\n"
                "_Silakan ketik *Nama Lengkap* atau *NIM* yang sesuai untuk melihat Dosen Wali._"
            )

    return None


def format_kartu_dpa(row):
    return (
        "👨‍🏫 *DATA DOSEN PEMBIMBING AKADEMIK (DPA)*\n\n"
        f"• *Nama:* {row['NAMA LENGKAP']}\n"
        f"• *NIM:* {row['NIM']}\n"
        f"• *Program Studi:* {row['PROGRAM STUDI']}\n"
        f"• *Kelas:* 2025 {row['Kelas']}\n"
        f"• *Dosen Wali:* {row['Dosen Wali']}"
    )


# --- 5. FUNGSI PREDIKSI AI (MLP NEURAL NETWORK) ---
def bersihkan_kalimat(kalimat):
    kalimat = re.sub(r'[^\w\s]', '', kalimat.lower())
    kata_kata = kalimat.split()
    return [stemmer.stem(kata) for kata in kata_kata]


def buat_bag_of_words(kalimat):
    kata_kalimat = bersihkan_kalimat(kalimat)
    bag = [1 if w in kata_kalimat else 0 for w in words]
    return np.array([bag])


def prediksi_jawaban(pesan):
    # Prioritas 1: Cek apakah pesan menyebut nama spesifik dosen
    jawaban_dosen = cari_kontak_dosen(pesan)
    if jawaban_dosen:
        return jawaban_dosen

    # Prioritas 2: Cek apakah pesan adalah pencarian Nama/NIM mahasiswa di CSV DPA
    jawaban_dpa = cari_data_dpa(pesan)
    if jawaban_dpa:
        return jawaban_dpa

    # Prioritas 3: Gunakan Model AI (Neural Network) untuk pertanyaan layanan akademik & panduan menu
    bow = buat_bag_of_words(pesan)
    probabilitas = model.predict_proba(bow)[0]
    indeks_tertinggi = np.argmax(probabilitas)
    skor_keyakinan = probabilitas[indeks_tertinggi]

    if skor_keyakinan > 0.65:
        tag_terpilih = classes[indeks_tertinggi]
        for intent in intents['intents']:
            if intent['tag'] == tag_terpilih:
                return random.choice(intent['responses'])

    return (
        "Maaf, SCALE belum memahami pertanyaan tersebut. 🤔\n\n"
        "Ketik *menu* untuk melihat daftar layanan, atau ketik *Nama Lengkap / NIM* untuk mengecek Dosen Wali."
    )


def kirim_pesan_wa(target, pesan):
    url = "https://api.fonnte.com/send"
    headers = {"Authorization": FONNTE_TOKEN}
    payload = {"target": target, "message": pesan}
    response = requests.post(url, headers=headers, data=payload)
    print(f"📤 Status kirim Fonnte: {response.text}")


@app.route('/whatsapp', methods=['POST'])
def webhook_whatsapp():
    data = request.json or request.form
    pengirim = data.get('sender')
    pesan = data.get('message')

    if pengirim and pesan:
        print(f"📩 Pesan masuk dari {pengirim}: {pesan}")
        balasan = prediksi_jawaban(pesan)
        kirim_pesan_wa(pengirim, balasan)

    return jsonify({"status": "ok"}), 200


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"Server Chatbot SCALE (AI + Database DPA & Dosen) berjalan di port {port}...")
    app.run(host="0.0.0.0", port=port)