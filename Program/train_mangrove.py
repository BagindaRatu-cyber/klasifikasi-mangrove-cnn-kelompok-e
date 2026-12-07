import json
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from keras import layers, models

# ==========================================
# 1. KONFIGURASI PARAMETER & PATH
# ==========================================
BASE_DIR = "dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "training")
VAL_DIR = os.path.join(BASE_DIR, "validation")
TEST_DIR = os.path.join(BASE_DIR, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
SEED = 42

MODEL_SAVE_PATH = "model_mangrove_terbaik.keras"
CLASS_NAMES_PATH = "class_names.json"

# ==========================================
# 2. MEMUAT DATASET (TRAIN, VAL, TEST)
# ==========================================
print("Memuat dataset dari folder...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

# Simpan daftar nama kelas (jenis mangrove) ke file JSON
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Kelas terdeteksi ({num_classes} jenis): {class_names}")

with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
  json.dump(class_names, f, ensure_ascii=False, indent=4)

# Optimasi performa pembacaan data
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 3. DATA AUGMENTATION & ARSITEKTUR CNN
# ==========================================
# Augmentasi hanya aktif saat proses training berlangsung
data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.15),
    ],
    name="augmentasi_daun",
)

# Gunakan EfficientNetB0 (sudah memiliki rescaling internal 0-255)
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # Bekukan bobot dasar pada tahap 1

# Bangun arsitektur lengkap
inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs, name="CNN_Identifikasi_Mangrove")

# ==========================================
# 4. TAHAP 1: PELATIHAN FEATURE EXTRACTION
# ==========================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_tahap1 = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
]

print("\n--- Memulai Tahap 1: Transfer Learning ---")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    callbacks=callbacks_tahap1,
)

# ==========================================
# 5. TAHAP 2: FINE-TUNING (PENINGKATAN AKURASI)
# ==========================================
print("\n--- Memulai Tahap 2: Fine-Tuning ---")
base_model.trainable = True

# Bekukan layer awal, latih ulang 30 layer terakhir agar fokus pada tekstur daun
for layer in base_model.layers[:-30]:
  layer.trainable = False

# Pastikan BatchNormalization tetap beku agar statistik fitur tidak rusak
for layer in base_model.layers:
  if isinstance(layer, tf.keras.layers.BatchNormalization):
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # LR sangat kecil
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_tahap2 = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    ),
]

total_epochs = len(history1.history["loss"]) + FINE_TUNE_EPOCHS
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=len(history1.history["loss"]),
    callbacks=callbacks_tahap2,
)

# ==========================================
# 6. EVALUASI PADA DATASET TEST
# ==========================================
print("\n--- Evaluasi Akhir pada Folder Test ---")
best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
test_loss, test_acc = best_model.evaluate(test_ds)
print(f"Akurasi Dataset Test : {test_acc * 100:.2f}%")
print(f"Loss Dataset Test    : {test_loss:.4f}")

# Ambil seluruh prediksi & label asli dari test_ds
y_true = []
y_pred = []

for images, labels in test_ds:
  preds = best_model.predict(images, verbose=0)
  y_true.extend(labels.numpy())
  y_pred.extend(np.argmax(preds, axis=1))

print("\nLaporan Klasifikasi (Precision, Recall, F1-Score):")
print(classification_report(y_true, y_pred, target_names=class_names))

# Visualisasi Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.title("Confusion Matrix - Dataset Test Mangrove")
plt.xlabel("Prediksi Model")
plt.ylabel("Label Aktual")
plt.tight_layout()
plt.savefig("confusion_matrix_mangrove.png", dpi=300)
plt.show()