import os
import cv2
import re
from pathlib import Path
from tqdm import tqdm

# ============================================================
# KONFIGURASI LOKAL (LAPTOP)
# ============================================================
# Anda bisa mengisi path default folder cross_dataset Anda di sini, 
# atau membiarkannya kosong agar diminta melalui input terminal saat dijalankan.
DEFAULT_INPUT_ROOT = r"D:\Kuliah\Semester 10\Tugas Akhir\Dataset\BISINDO 40 KATA\cross_dataset_preprocessed"
DEFAULT_CACHE_ROOT = r"D:\Kuliah\Semester 10\Tugas Akhir\Dataset\BISINDO 40 KATA\cached_cross_dataset"

IMAGE_QUALITY = 95
video_extensions = (".mp4", ".avi", ".mov", ".mkv")

# ============================================================
# INPUT DIREKTORI SUMBER & CACHE
# ============================================================
print("=== SCRIPT FRAME CACHING LOKAL (CROSS-DATASET) ===")

user_input_path = input(f"Masukkan path folder 'cross_dataset' (Tekan Enter untuk pakai default):\n-> ").strip('\"\'')
SOURCE_ROOT = user_input_path if user_input_path else DEFAULT_INPUT_ROOT

if not os.path.exists(SOURCE_ROOT):
    print(f"[ERROR] Path direktori input tidak ditemukan: {SOURCE_ROOT}")
    exit()

user_cache_path = input(f"Masukkan path folder penyimpanan cache (Tekan Enter untuk pakai default):\n-> ").strip('\"\'')
CACHE_ROOT = user_cache_path if user_cache_path else DEFAULT_CACHE_ROOT

print(f"\n[INFO] SOURCE_ROOT ditetapkan di : {SOURCE_ROOT}")
print(f"[INFO] CACHE_ROOT ditetapkan di  : {CACHE_ROOT}\n")

# ============================================================
# FUNGSI CACHE VIDEO -> JPEG FRAMES
# ============================================================
def cache_video(video_path, output_dir):
    """
    Membaca video dari folder label, lalu menyimpan seluruh frame sebagai JPEG 
    dengan format penamaan berurutan numerik (000000.jpg, 000001.jpg, dst.).
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[WARNING] Tidak dapat membuka video: {video_path}")
        return False

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_path = os.path.join(output_dir, f"{frame_idx:06d}.jpg")
        cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, IMAGE_QUALITY])
        frame_idx += 1

    cap.release()
    
    if frame_idx == 0:
        print(f"[WARNING] Tidak ada frame terekstrak dari: {video_path}")
        return False
        
    return True

# ============================================================
# PENCARIAN FILE VIDEO & EKSEKUSI CACHING
# ============================================================
video_paths = []
print("[INFO] Menelusuri file video berdasarkan struktur folder label...")

for root, dirs, files in os.walk(SOURCE_ROOT):
    for file in files:
        if file.lower().endswith(video_extensions):
            video_paths.append(os.path.join(root, file))

print(f"Total keseluruhan video ditemukan: {len(video_paths)}")

if len(video_paths) == 0:
    print("[ERROR] Tidak ada file video yang ditemukan! Periksa kembali path folder Anda.")
else:
    for video_path in tqdm(video_paths, desc="Caching videos to JPEG"):
        # Mempertahankan struktur subfolder (misal: label1/BISINDO_Belajar_001.mp4)
        relative_path = os.path.relpath(video_path, SOURCE_ROOT)
        
        # Pisahkan direktori dan nama file video tanpa ekstensi
        rel_dir = os.path.dirname(relative_path)
        file_name_without_ext = os.path.splitext(os.path.basename(relative_path))[0]
        
        # Tentukan folder output khusus untuk video ini di dalam CACHE_ROOT
        output_dir = os.path.join(CACHE_ROOT, rel_dir, file_name_without_ext)
        
        # Eksekusi caching video ke frame gambar
        cache_video(video_path, output_dir)

    print("\n[SUKSES] Caching seluruh dataset lokal selesai!")
    print(f"Frame tersimpan rapi di direktori: {os.path.abspath(CACHE_ROOT)}")