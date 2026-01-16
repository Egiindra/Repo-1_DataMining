import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# --- PRAKTEK REGRESI LINEAR SEDERHANA ---
# Kasus: Menebak keuntungan jual es krim berdasarkan suhu.

# 1. DATA
# Ini datanya soal jualan es krim dan suhu udara.
# Katanya kalau makin panas, es krim makin laku. saya mau buktiin.
data = pd.read_csv("Ice Cream Sales - temperatures.csv")


print("Ini 5 baris data teratas:")
print(data.head())

# 2. SIAPIN DATA (MEMISAHKAN SOAL DAN JAWABAN)
# X itu 'Temperature' (Fitur/Penyebab) -> Harus bentuk tabel (2D)
# y itu 'Ice Cream Profits' (Target/Akibat)
X = data[['Temperature']]
y = data['Ice Cream Profits']

# 3. GAMBAR DULU (VISUALISASI)
# Biar yakin, kita plot titik-titik nya.
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='blue')
plt.title("Hubungan Suhu vs Penjualan Es Krim")
plt.xlabel("Suhu (Temperature)")
plt.ylabel("Keuntungan (Profit)")
plt.show()

# 4. BAGI DATA (TRAINING vs TESTING)
# Jangan kasih semua data buat belajar, sisain dikit buat ujian (testing).
# 80% belajar, 20% ujian.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. LATIH MODEL (PROSES BELAJAR)
# Kita panggil algoritma 'LinearRegression' (Garis Lurus)
model = LinearRegression()
# Suruh dia belajar dari data training
model.fit(X_train, y_train)
print("Komputer sudah selesai belajar!")

# 6. TES HASILNYA
# Seberapa pinter dia? (Skor R2, maks 1.0)
print(f"Akurasi model (Skor R2): {model.score(X_test, y_test)}")