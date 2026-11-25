import json
import pickle
import random
import numpy as np
import matplotlib.pyplot as plt
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.neural_network import MLPClassifier

# 1. Inisialisasi Stemmer Bahasa Indonesia (Sastrawi)
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 2. Load Dataset
with open('intents.json', encoding='utf-8') as file:
    data = json.load(file)

words = []
classes = []
documents = []
tanda_baca = ['?', '!', '.', ',', '-', '(', ')', '"', "'"]

def bersihkan_teks(kalimat):
    kalimat = kalimat.lower()
    for char in tanda_baca:
        kalimat = kalimat.replace(char, ' ')
    kata_list = kalimat.split()
    return [stemmer.stem(kata) for kata in kata_list]

# 3. Ekstraksi Kata & Kategori (Tag)
for intent in data['intents']:
    for pattern in intent['patterns']:
        kata_dasar = bersihkan_teks(pattern)
        words.extend(kata_dasar)
        documents.append((kata_dasar, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

print(f"Total pola kalimat (patterns): {len(documents)}")
print(f"Total kategori layanan (classes): {len(classes)}")
print(f"Total kosakata unik (words): {len(words)}")

# Simpan kamus kata dan kelas
pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# 4. Pembuatan Data Training (Bag of Words)
training = []
for doc in documents:
    bag = []
    kata_pola = doc[0]
    for w in words:
        bag.append(1) if w in kata_pola else bag.append(0)
    
    label_index = classes.index(doc[1])
    training.append([bag, label_index])

random.shuffle(training)
train_x = np.array([item[0] for item in training])
train_y = np.array([item[1] for item in training])

# 5. Membangun & Melatih Arsitektur Neural Network (MLP) dari 0
print("\nMemulai proses training AI SCALE...")
model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    verbose=True
)

model.fit(train_x, train_y)

# Hitung akurasi akhir pada data latih
akurasi = model.score(train_x, train_y) * 100
print(f"\n✅ Training selesai! Akurasi Model: {akurasi:.2f}%")

# Simpan otak AI hasil training ke file .pkl
pickle.dump(model, open('model_scale.pkl', 'wb'))
print("💾 File 'model_scale.pkl', 'words.pkl', dan 'classes.pkl' berhasil disimpan.")

# 6. Simpan Grafik Loss Training (Untuk Bahan Laporan/Presentasi)
plt.figure(figsize=(7, 4))
plt.plot(model.loss_curve_, label='Training Loss', color='blue')
plt.title('Grafik Penurunan Loss Model Neural Network SCALE')
plt.xlabel('Iterasi (Epoch)')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig('grafik_training_scale.png')
print("📊 Grafik evaluasi disimpan sebagai 'grafik_training_scale.png'.")