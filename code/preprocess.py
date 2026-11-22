import os
import subprocess
import cv2
import mediapipe as mp
from concurrent.futures import ThreadPoolExecutor

def get_smart_crop_params(video_path, padding_factor=0.3):
    """
    Mendeteksi pose HANYA pada frame pertama untuk stabilisasi crop (mencegah jitter)
    dengan penambahan efek zoom out (padding) agar rentangan gestur tidak terpotong.
    """
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return None 
        
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Inisialisasi lokal untuk mencegah isu thread-safety pada MediaPipe
    with mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(frame_rgb)
    
    if not results.pose_landmarks:
        return None 
        
    landmarks = results.pose_landmarks.landmark
    # Mengambil koordinat bahu (11, 12), pinggul (23, 24), dan hidung (0)
    x_coords = [landmarks[i].x * w for i in [11, 12, 23, 24, 0]] 
    y_coords = [landmarks[i].y * h for i in [11, 12, 23, 24, 0]]
    
    # Menemukan batas luar (bounding box) tubuh secara ketat
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)
    
    box_width = x_max - x_min
    box_height = y_max - y_min
    
    # Menerapkan efek zoom out (padding) pada tiap sisi
    x_min_zoomed = x_min - (box_width * padding_factor)
    y_min_zoomed = y_min - (box_height * padding_factor)
    x_max_zoomed = x_max + (box_width * padding_factor)
    y_max_zoomed = y_max + (box_height * padding_factor)
    
    # Pastikan area pemotongan berbentuk persegi (square) agar tidak distorsi saat scale
    new_width = x_max_zoomed - x_min_zoomed
    new_height = y_max_zoomed - y_min_zoomed
    crop_size = int(max(new_width, new_height))
    
    # Titik tengah dari bounding box yang sudah di-zoom
    center_x = (x_min_zoomed + x_max_zoomed) / 2
    center_y = (y_min_zoomed + y_max_zoomed) / 2
    
    # Menentukan titik kiri atas (x, y) untuk FFmpeg
    crop_x = int(center_x - (crop_size / 2))
    crop_y = int(center_y - (crop_size / 2))
    
    # Mencegah ukuran crop melebihi batas resolusi video asli
    crop_size = min(crop_size, min(w, h))
    
    # Clamping agar titik potong tidak keluar dari batas frame (0 sampai max frame)
    crop_x = max(0, min(crop_x, w - crop_size))
    crop_y = max(0, min(crop_y, h - crop_size))
    
    return crop_x, crop_y, crop_size

def process_video(filename, input_dir, output_dir):
    # Membedah nama file (contoh: signer0_label0_sample1.mp4)
    # Pisahkan berdasarkan garis bawah '_'
    parts = filename.split('_')
    if len(parts) >= 2:
        signer_folder = parts[0]  # Menangkap 'signer0'
        label_folder = parts[1]   # Menangkap 'label0'
    else:
        # Fallback jika ada file yang tidak sesuai format penamaan
        signer_folder = "unknown_signer"
        label_folder = "unknown_label"

    # Menyusun hierarki folder tujuan: output_dir / signer_folder / label_folder
    target_dir = os.path.join(output_dir, signer_folder, label_folder)
    
    # Buat folder secara otomatis jika belum ada
    os.makedirs(target_dir, exist_ok=True)
    
    input_path = os.path.join(input_dir, filename)
    out_path = os.path.join(target_dir, filename)
    
    params = get_smart_crop_params(input_path, padding_factor=0.3)
    
    if params:
        cx, cy, csize = params
        vf_command = f"crop={csize}:{csize}:{cx}:{cy},scale=256:256"
    else:
        vf_command = "crop='min(in_w,in_h)':'min(in_w,in_h)',scale=256:256"

    command = [
        r"C:\ffmpeg\bin\ffmpeg.exe", "-y", "-i", input_path,
        "-vf", vf_command,
        "-c:v", "libx264", "-crf", "23", "-c:a", "copy", out_path
    ]
    
    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
        return f"[SELESAI] Dipindah ke {signer_folder}/{label_folder}/"
    except subprocess.CalledProcessError as e:
        return f"[GAGAL] {filename} (Error: {e})"

if __name__ == "__main__":
    input_dir = input("Direksi folder: ").strip('\"\'')
    if not os.path.isdir(input_dir):
        print("Folder tidak ditemukan.")
        exit()
        
    output_dir = f"{input_dir}_preprocessed"
    os.makedirs(output_dir, exist_ok=True)
    
    valid_exts = (".mp4", ".avi", ".mov", ".mkv")
    videos = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)]
    
    print(f"\nMemproses dan mengurutkan {len(videos)} video ke dalam folder Signer & Label...")
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_video, v, input_dir, output_dir) for v in videos]
        for i, future in enumerate(futures, 1):
            print(f"Video {i}/{len(videos)} -> {future.result()}")
            
    print("\nSmart Cropping & Pembagian Folder Selesai!")