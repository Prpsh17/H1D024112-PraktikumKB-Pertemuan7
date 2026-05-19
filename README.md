# Penjelasan Kode: pert7.ipynb

File ini berisi implementasi Jaringan Saraf Tiruan (Artificial Neural Network) menggunakan TensorFlow dan Keras untuk mengklasifikasikan dataset Iris. Berikut adalah penjelasan fungsi dari setiap baris kodenya.

## Sel 1: Import Library

```python
pip install tensorflow
```
- Menginstal library `tensorflow` melalui pip.

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
```
- `import tensorflow as tf`: Mengimpor library TensorFlow yang digunakan untuk membangun model Machine Learning/Deep Learning.
- `from tensorflow.keras.models import Sequential`: Mengimpor kelas `Sequential` dari Keras untuk membuat model jaringan saraf tiruan secara berurutan (layer demi layer).
- `from tensorflow.keras.layers import Dense, Input`: Mengimpor layer `Dense` (layer yang terhubung penuh/fully connected) dan `Input` (untuk mendefinisikan bentuk input data) dari Keras.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```
- `import pandas as pd`: Mengimpor Pandas untuk manipulasi dan analisis data dalam bentuk DataFrame.
- `import numpy as np`: Mengimpor NumPy untuk operasi matematika dan array multidimensi.
- `import matplotlib.pyplot as plt`: Mengimpor library Matplotlib untuk membuat visualisasi grafik.
- `import seaborn as sns`: Mengimpor library Seaborn yang dibangun di atas Matplotlib untuk membuat visualisasi statistik yang lebih menarik (seperti confusion matrix).

```python
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
```
- `from sklearn.preprocessing import LabelEncoder`: Mengimpor `LabelEncoder` dari Scikit-Learn untuk mengubah label teks (kategorik) menjadi angka (numerik).
- `from sklearn.model_selection import train_test_split`: Mengimpor fungsi untuk membagi dataset menjadi data latih (train) dan data uji (test/validation).
- `from sklearn.metrics import confusion_matrix`: Mengimpor fungsi untuk membuat confusion matrix guna mengevaluasi performa model klasifikasi.

---

## Sel 2: Pemrosesan Data, Pelatihan, dan Evaluasi Model

### 1. Memuat dan Memisahkan Data

```python
dataset = pd.read_csv('http://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data', header=None, sep=',')
```
- Membaca dataset Iris langsung dari URL web UCI menggunakan Pandas. `header=None` menandakan file tidak memiliki baris judul kolom.

```python
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
```
- `X = ...`: Mengambil semua baris dan kolom kecuali kolom terakhir (fitur/variabel independen: sepal length, sepal width, dll) lalu diubah menjadi array NumPy.
- `y = ...`: Mengambil semua baris tetapi hanya kolom terakhir saja yang berisi label/kelas dari bunga iris (variabel dependen).

```python
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
```
- `label_encoder = ...`: Membuat objek pemroses label.
- `y = ...`: Mengubah teks label (seperti 'Iris-setosa') menjadi angka numerik (0, 1, 2) agar bisa diproses oleh model saraf tiruan.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- Membagi data (`X` dan `y`) menjadi 80% data latih (train) dan 20% data uji/validasi (test). `random_state=42` digunakan agar pembagian data ini konsisten saat dijalankan ulang.

### 2. Membangun Arsitektur Model

```python
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(1000, activation='relu'),
    Dense(500, activation='relu'),
    Dense(300, activation='relu'),
    Dense(3, activation='softmax')
])
```
- `model = Sequential([...])`: Memulai pembuatan model jaringan secara berurutan.
- `Input(...)`: Menentukan bentuk input data berdasarkan jumlah fitur (kolom) di `X_train` yaitu 4 fitur.
- `Dense(1000, ...)`: Membuat hidden layer pertama dengan 1000 neuron dan fungsi aktivasi ReLU.
- `Dense(500, ...)`: Membuat hidden layer kedua dengan 500 neuron dan fungsi aktivasi ReLU.
- `Dense(300, ...)`: Membuat hidden layer ketiga dengan 300 neuron dan fungsi aktivasi ReLU.
- `Dense(3, ...)`: Membuat output layer dengan 3 neuron (karena ada 3 kelas bunga iris) dan fungsi aktivasi Softmax (untuk menghasilkan nilai probabilitas).

```python
model.summary()
```
- Menampilkan ringkasan arsitektur model, parameter yang dipelajari, dan bentuk output pada setiap layernya ke layar.

### 3. Kompilasi dan Pelatihan Model

```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```
- Mengonfigurasi proses pelatihan.
- `optimizer='adam'`: Menggunakan algoritma optimasi Adam untuk memperbarui bobot neural network.
- `loss='sparse_categorical_crossentropy'`: Menggunakan fungsi kerugian ini karena label kelas (`y`) berupa bilangan bulat (0, 1, 2), bukan one-hot encoding.
- `metrics=['accuracy']`: Mengukur keakuratan prediksi dari model selama proses pelatihan.

```python
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)
```
- Melatih model dengan data latih (`X_train`, `y_train`).
- `epochs=50`: Proses pelatihan diulang sebanyak 50 kali iterasi pada seluruh dataset latih.
- `batch_size=32`: Memperbarui bobot model setiap setelah melihat 32 sampel data secara bersamaan.
- `validation_data=...`: Mengevaluasi performa dengan data uji setiap epoch berakhir. Hasil metrik disimpan pada variabel `history`.

### 4. Evaluasi dan Visualisasi Performa

```python
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Loss: {loss}, Accuracy: {accuracy}")
```
- Mengevaluasi model sekali lagi menggunakan data pengujian akhir (`X_test`, `y_test`) dan mencetak nilai error (loss) serta akurasinya (accuracy).

```python
pd.DataFrame(history.history).plot(figsize=(10,6))
plt.show()
```
- Mengambil riwayat metrik (akurasi dan loss dari training dan validasi) dari objek `history`, mengubahnya jadi objek DataFrame Pandas, lalu menampilkannya sebagai visualisasi grafik garis.

```python
predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)
```
- `predictions = ...`: Meminta model untuk memprediksi probabilitas kelas dari data `X_test`.
- `predicted_classes = ...`: Mengambil indeks dari nilai probabilitas tertinggi di tiap baris prediksi menggunakan `argmax()`, sehingga didapat tebakan akhir kelas dalam bentuk angka.

```python
print("Prediksi:", predicted_classes)
print("Label Asli:", y_test)
```
- Menampilkan hasil tebakan prediksi dari model dan membandingkannya langsung dengan label aslinya yang benar.

### 5. Confusion Matrix

```python
cm = confusion_matrix(y_test, predicted_classes)
```
- Membuat objek confusion matrix menggunakan data aktual (`y_test`) dan data prediksi (`predicted_classes`) untuk mengetahui di mana kesalahan tebakan model.

```python
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()
```
- Mengatur ukuran bidang visualisasi Matplotlib menjadi 8x6.
- Memvisualisasikan confusion matrix dalam bentuk Heatmap interaktif dari Seaborn. 
- `annot=True` menambahkan teks angka di dalam petak warna, dan sumbu-sumbunya diberi label teks asli dari nama bunga (`label_encoder.classes_`).
- Menambahkan judul sumbu dan judul grafik lalu menampilkannya menggunakan `plt.show()`.

### 6. Fungsi Prediksi Input Baru (Interaktif)

```python
def predict_new_data():
```
- Mendefinisikan sebuah fungsi baru bernama `predict_new_data` untuk menerima masukan khusus dari user.

```python
    try:
        sepal_length = float(input("Masukkan sepal length: "))
        sepal_width = float(input("Masukkan sepal width: "))
        petal_length = float(input("Masukkan petal length: "))
        petal_width = float(input("Masukkan petal width: "))
```
- Menggunakan `try` block untuk berjaga-jaga jika inputnya error.
- Menggunakan fungsi bawaan `input()` untuk menanyakan masukan, yang kemudian diubah bentuknya dari teks string menjadi bilangan desimal/pecahan dengan fungsi `float()`.

```python
        new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
```
- Menyusun fitur-fitur masukan dari pengguna menjadi matriks 2D menggunakan `np.array` karena model Keras hanya menerima input data 2D.

```python
        prediction = model.predict(new_data)
        predicted_class = prediction.argmax(axis=1)
```
- Melakukan prediksi (`model.predict`) pada `new_data`.
- Mencari kelas yang memiliki probabilitas tertinggi pada prediksi menggunakan fungsi `argmax()`.

```python
        predicted_label = label_encoder.inverse_transform(predicted_class)
        print(f"Prediksi kelas: {predicted_label[0]}")
```
- Fungsi `inverse_transform`: Menerjemahkan angka tebakan yang numerik (misal 0, 1, 2) kembali menjadi nama kelas yang asli dalam wujud string teks (seperti 'Iris-setosa').
- Menampilkan hasil kelas tersebut ke layar.

```python
    except ValueError:
        print("Input tidak valid. Masukkan angka.")
```
- Block `except` ini berjalan jika pengguna menginputkan teks/karakter huruf biasa alih-alih angka, sehingga menampilkan pesan error custom ("Input tidak valid") alih-alih programnya berhenti secara paksa/crash.

```python
predict_new_data()
```
- Perintah eksekusi untuk memanggil dan menjalankan fungsi interaktif tersebut saat script dieksekusi sampai di baris paling bawah.
