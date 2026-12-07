import json
import os

# Menyembunyikan log teknis TensorFlow agar tampilan terminal bersih
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf

# ==========================================
# KONFIGURASI
# ==========================================
MODEL_PATH = "model_mangrove_terbaik.keras"
CLASS_NAMES_PATH = "class_names.json"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.70  # Ambang batas keyakinan minimal (70%)

print("Memuat model CNN mangrove, mohon tunggu...")
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
  class_names = json.load(f)
print("Model siap digunakan!\n")


def muat_dan_proses_gambar(image_path):
  """Membaca gambar JPG/PNG (termasuk PNG transparan) dan mengubahnya ke format RGB 224x224."""
  pil_img = Image.open(image_path)

  # Jika PNG memiliki latar belakang transparan (RGBA/LA), ubah ke latar putih
  if pil_img.mode in ("RGBA", "LA") or (
      pil_img.mode == "P" and "transparency" in pil_img.info
  ):
    background = Image.new("RGB", pil_img.size, (255, 255, 255))
    rgba_img = pil_img.convert("RGBA")
    background.paste(rgba_img, mask=rgba_img.split()[3])
    pil_img = background
  else:
    pil_img = pil_img.convert("RGB")

  pil_img_resized = pil_img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
  img_array = np.array(pil_img_resized, dtype=np.float32)
  img_batch = np.expand_dims(img_array, axis=0)  # Bentuk: (1, 224, 224, 3)
  return pil_img, img_batch


def prediksi_gambar_mangrove(image_path, tampilkan_gambar=True):
  """Memprediksi jenis daun mangrove dari satu file gambar (JPG/PNG)."""
  if not os.path.isfile(image_path):
    print(f"\n[Error] File tidak ditemukan: '{image_path}'")
    print("Pastikan lokasi folder, nama file, dan ekstensi (.jpg/.png) benar.\n")
    return

  try:
    img_asli, img_batch = muat_dan_proses_gambar(image_path)
  except Exception as e:
    print(f"\n[Error] Gagal membaca file gambar: {e}\n")
    return

  # Lakukan prediksi
  predictions = model.predict(img_batch, verbose=0)[0]
  predicted_idx = int(np.argmax(predictions))
  predicted_class = class_names[predicted_idx]
  confidence = float(predictions[predicted_idx])

  # Cetak hasil analisis
  print("\n" + "=" * 52)
  print(f"File Gambar      : {os.path.basename(image_path)}")
  print(f"Format File      : {os.path.splitext(image_path)[1].upper()}")

  if confidence < CONFIDENCE_THRESHOLD:
    print("Status           : TIDAK DIKENALI / RAGU-RAGU")
    print(
        f"Dugaan Terdekat  : {predicted_class} ({confidence * 100:.2f}%)"
    )
    print(
        "Catatan          : Gambar mungkin bukan daun mangrove atau"
        " pencahayaan kurang jelas."
    )
  else:
    print(f"Jenis Mangrove   : {predicted_class}")
    print(f"Tingkat Akurasi  : {confidence * 100:.2f}%")

  print("\nRincian Probabilitas Semua Kelas:")
  for i, kelas in enumerate(class_names):
    print(f"  - {kelas:<25}: {predictions[i] * 100:.2f}%")
  print("=" * 52 + "\n")

  # Tampilkan jendela gambar hasil prediksi
  if tampilkan_gambar:
    plt.figure(figsize=(6, 6))
    plt.imshow(img_asli)
    plt.axis("off")
    label_judul = (
        f"Prediksi: {predicted_class} ({confidence * 100:.1f}%)"
        if confidence >= CONFIDENCE_THRESHOLD
        else f"Meragukan: {predicted_class}? ({confidence * 100:.1f}%)"
    )
    plt.title(
        label_judul,
        fontsize=12,
        fontweight="bold",
        color="darkgreen" if confidence >= CONFIDENCE_THRESHOLD else "red",
    )
    plt.tight_layout()
    plt.show()


# ==========================================
# PROGRAM UTAMA (INPUT INTERAKTIF)
# ==========================================
if __name__ == "__main__":
  print("Ketik 'keluar' untuk menghentikan program.\n")

  while True:
    # Menerima input lokasi gambar sesuai format yang diinginkan
    lokasi = input("Masukkan lokasi gambar:\n")

    # Bersihkan tanda kutip jika pengguna melakukan drag-and-drop file ke terminal
    lokasi_bersih = lokasi.strip().strip('"').strip("'")

    if lokasi_bersih.lower() in ("keluar", "exit", "q"):
      print("Program selesai.")
      break

    if not lokasi_bersih:
      continue

    prediksi_gambar_mangrove(lokasi_bersih, tampilkan_gambar=True)