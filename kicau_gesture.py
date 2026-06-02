import cv2
import mediapipe as mp
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import time

class ARStickerApp:
    def __init__(self, window, window_title, sticker_path1, sticker_path2):
        self.window = window
        self.window.title(window_title)
        
        # Inisialisasi Kamera
        self.video_source = 0
        self.vid = cv2.VideoCapture(self.video_source)
        
        # Setup GUI (Tkinter Canvas)
        self.canvas = tk.Canvas(window, width=640, height=480, bg='black')
        self.canvas.pack()
        
        # Label Status
        self.status_label = tk.Label(window, text="Angkat telapak tangan! Kiri: Stiker 1, Kanan: Stiker 2", font=("Arial", 14))
        self.status_label.pack(pady=10)

        # Inisialisasi MediaPipe untuk Deteksi Tangan
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
        self.mp_draw = mp.solutions.drawing_utils

        # Inisialisasi Aliran Video Stiker
        self.sticker_vid1 = cv2.VideoCapture(sticker_path1)
        self.sticker_vid2 = cv2.VideoCapture(sticker_path2)
        
        # Menetapkan video stiker awal
        self.current_sticker_vid = self.sticker_vid1
        self.last_side = None # Menjaga stiker tetap menyala saat tangan masih di sisi yang sama

        # Ukuran stiker
        self.sticker_w, self.sticker_h = 150, 150 
        
        # Mulai loop aplikasi
        self.update_webcam()
        self.window.mainloop()

    def update_webcam(self):
        ret, webcam_frame = self.vid.read()
        if ret:
            # Mirror frame webcam agar seperti cermin
            webcam_frame = cv2.flip(webcam_frame, 1)
            
            # Buat salinan frame untuk mendeteksi tangan
            hands_detection_frame = cv2.cvtColor(webcam_frame, cv2.COLOR_BGR2RGB)
            
            # Proses deteksi tangan
            results = self.hands.process(hands_detection_frame)

            # Jika tangan terdeteksi
            if results.multi_hand_landmarks:
                # Dapatkan koordinat telapak tangan
                hand_landmarks = results.multi_hand_landmarks[0]
                palm_x_norm = hand_landmarks.landmark[0].x # x terklasifikasi 0-1
                palm_y_norm = hand_landmarks.landmark[0].y # y terklasifikasi 0-1
                
                # Konversi koordinat normal ke koordinat piksel webcam
                webcam_w, webcam_h = webcam_frame.shape[1], webcam_frame.shape[0]
                palm_x = int(palm_x_norm * webcam_w)
                palm_y = int(palm_y_norm * webcam_h)

                # Menentukan video stiker berdasarkan posisi tangan (kiri/kanan)
                side = "right" if palm_x_norm > 0.5 else "left"
                if side != self.last_side:
                    if side == "right":
                        self.current_sticker_vid = self.sticker_vid2
                        self.status_label.config(text="Stiker 2 Aktif (Kanan)", fg="blue")
                    else:
                        self.current_sticker_vid = self.sticker_vid1
                        self.status_label.config(text="Stiker 1 Aktif (Kiri)", fg="green")
                    
                    # Reset stiker video ke awal saat berganti
                    self.current_sticker_vid.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.last_side = side

                # Mengambil dan memproses bingkai video stiker
                ret_sticker, sticker_frame = self.current_sticker_vid.read()
                
                # Jika video stiker berakhir, putar ulang dari awal
                if not ret_sticker:
                    self.current_sticker_vid.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret_sticker, sticker_frame = self.current_sticker_vid.read()
                
                if ret_sticker:
                    # Ubah ukuran stiker
                    sticker_frame_resized = cv2.resize(sticker_frame, (self.sticker_w, self.sticker_h))
                    
                    # Menghitung koordinat penempatan stiker (di atas telapak tangan)
                    sticker_x = palm_x - self.sticker_w // 2
                    sticker_y = palm_y - self.sticker_h - 20 # Offset ke atas dari telapak tangan
                    
                    # Menangani batas layar agar stiker tidak keluar
                    sticker_x = max(0, min(sticker_x, webcam_w - self.sticker_w))
                    sticker_y = max(0, min(sticker_y, webcam_h - self.sticker_h))
                    
                    # Menyiapkan stiker dan mask untuk compositing (transparansi)
                    # Mengambil saluran abu-abu sebagai mask (asumsi latar belakang hitam)
                    sticker_gray = cv2.cvtColor(sticker_frame_resized, cv2.COLOR_BGR2GRAY)
                    
                    # Membuat mask biner: putih (foreground) dan hitam (background)
                    # Ambang batas rendah (10) untuk menangkap detail subjek non-hitam
                    _, mask = cv2.threshold(sticker_gray, 10, 255, cv2.THRESH_BINARY)
                    
                    # Mask terbalik: hitam (foreground) dan putih (background)
                    mask_inv = cv2.bitwise_not(mask)
                    
                    # Mengisolasi wilayah ROI (Region of Interest) dari webcam
                    roi = webcam_frame[sticker_y:sticker_y + self.sticker_h, sticker_x:sticker_x + self.sticker_w]
                    
                    # Pastikan mask dan ROI memiliki tipe data yang sama
                    # Jika menggunakan OpenCV versi lama, mungkin perlu konversi ini
                    if mask.dtype != roi.dtype:
                        mask = mask.astype(roi.dtype)
                        mask_inv = mask_inv.astype(roi.dtype)

                    # Gunakan mask untuk compositing:
                    # Menyamarkan latar belakang dari ROI webcam (menjadi hitam di lokasi subjek stiker)
                    img2_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
                    
                    # Menyamarkan latar belakang dari bingkai stiker (hanya menyisakan subjek stiker)
                    img1_fg = cv2.bitwise_and(sticker_frame_resized, sticker_frame_resized, mask=mask)
                    
                    # Menggabungkan foreground stiker dan background webcam yang sudah dimaask
                    dst = cv2.add(img1_fg, img2_bg)
                    
                    # Menempelkan kembali ROI yang sudah digabungkan ke bingkai webcam asli
                    webcam_frame[sticker_y:sticker_y + self.sticker_h, sticker_x:sticker_x + self.sticker_w] = dst

            # Konversi frame OpenCV (BGR) ke format Tkinter (RGB)
            frame_final_rgb = cv2.cvtColor(webcam_frame, cv2.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame_final_rgb))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

        # Ulangi fungsi ini setiap 10 milidetik (sekitar ~100fps untuk looping, tetapi frame stiker disesuaikan)
        self.window.after(10, self.update_webcam)

# Jalankan Aplikasi
if __name__ == '__main__':
    root = tk.Tk()
    app = ARStickerApp(root, "Aplikasi Kicau Mania AR Stiker", "video1.mp4", "video2.mp4")