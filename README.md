# Klasifikasi Citra Daun Mangrove (CNN)

Proyek Akhir Mata Kuliah Kecerdasan Buatan  
Program Studi Teknik Informatika - FTTK Universitas Maritim Raja Ali Haji (UMRAH)  
Semester 3 | Tahun Akademik 2026/2027

**Dosen Pengampu:**  
* Nola Ritha, S.T., M.Cs  
* Nurul Hayaty, S.T., M.Cs  

**Anggota Kelompok E:**  
1. Nayla Putri Zelfia (2501020091)  
2. Hanna Winda Nurilla (2501020096)  
3. Mujianti Pratiwi (2501020089)  
4. Hanifah Luthfia (2501020099)  
5. Ramlan Leonardo (2501020102)  
6. Rizki Ardiansyah (2501020087)  

---

## Tentang Proyek
Aplikasi ini dirancang untuk mengklasifikasikan jenis daun mangrove secara otomatis dari citra digital menggunakan metode **Convolutional Neural Network (CNN)** pada bidang Computer Vision. Sistem ini membantu mempermudah proses identifikasi spesies tanaman mangrove yang umumnya sulit dibedakan secara manual.

### Alur Kerja & Penggunaan Sistem
1. **Pelatihan Model (`train_mangrove.py`):** Sistem dilatih menggunakan dataset citra daun mangrove yang terbagi ke dalam data latih (`train`), validasi (`valid`), dan uji (`test`). Proses ini menghasilkan file model terlatih (`.keras`) beserta daftar label kelas (`class_names.json`).
2. **Input Gambar Uji:** Pengguna menyiapkan foto daun mangrove baru yang ingin diidentifikasi (sampel tersedia di folder `DataTest` atau `Dataset Sample`).
3. **Proses Prediksi (`predict_mangrove.py`):** Pengguna menjalankan program prediksi dengan memasukkan gambar uji tersebut. Model CNN kemudian memproses gambar dan menampilkan hasil prediksi jenis daun mangrove beserta tingkat akurasinya (*confidence score*).

## Tautan Proyek
* **Google Drive (Model `.keras`, Dataset Lengkap & Program):** https://drive.google.com/drive/folders/1uXawLYWTlpfm4UAQtxumGHzPXpxH1-Ds?usp=sharing
* **Video Demo:** [Tempel link video YouTube/Drive di sini]
* **Dataset Referensi:** https://data.mendeley.com/datasets/fc5sm4x88c/1

## Cara Menjalankan di Lokal
1. Clone atau download repositori ini, lalu unduh file model (`.keras`) dari Google Drive dan letakkan di dalam folder `Program/`.
2. Masuk ke folder `Program` dan install library yang dibutuhkan:
   ```bash
   cd Program
   pip install -r requirements.txt
