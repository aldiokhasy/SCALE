import json
import random
import pickle
import re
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


def cari_data_dpa(pesan):
    teks = pesan.strip().lower()
    # Bersihkan awalan jika user mengetik "cek dpa nama" atau "dpa nama"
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

    # C. Cek berdasarkan potongan nama (minimal 2 kata, atau 1 kata jika unik)
    kata_kunci = teks.split()
    if len(kata_kunci) >= 2:
        # Cari baris yang mengandung semua kata yang diketik user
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


# --- 4. FUNGSI PREDIKSI AI (MLP NEURAL NETWORK) ---
def bersihkan_kalimat(kalimat):
    kalimat = re.sub(r'[^\w\s]', '', kalimat.lower())
    kata_kata = kalimat.split()
    return [stemmer.stem(kata) for kata in kata_kata]


def buat_bag_of_words(kalimat):
    kata_kalimat = bersihkan_kalimat(kalimat)
    bag = [1 if w in kata_kalimat else 0 for w in words]
    return np.array([bag])


def prediksi_jawaban(pesan):
    # Prioritas 1: Cek apakah pesan adalah pencarian Nama/NIM mahasiswa di CSV
    jawaban_dpa = cari_data_dpa(pesan)
    if jawaban_dpa:
        return jawaban_dpa

    # Prioritas 2: Gunakan Model AI (Neural Network) untuk pertanyaan layanan akademik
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
    print("🚀 Server Chatbot SCALE (AI + Database DPA) berjalan di port 5000...")
    app.run(port=5000)