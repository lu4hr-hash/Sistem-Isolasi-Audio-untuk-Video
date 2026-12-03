<!-- using Gemini 4 Hydrogen -->

# Suara & Vision Isolator

Sistem analisis video multimodal dan isolasi suara berbasis **Python 3.12**, **FFmpeg**, **OpenCV**, **MediaPipe**, **Whisper**, **Demucs**, **SpeechBrain**, dan **FastAPI**.

## Fitur Utama

1. **Pemeriksaan Video Menyeluruh (7 Kriteria)**:
   - **Analisis Teknis Video**: Resolusi, FPS, codec, aspect ratio, bitrate, scene cut, dan intensitas gerakan.
   - **Analisis Kualitas Video**: Ketajaman (Laplacian variance), exposure, kontras RMS, dynamic range, noise visual (Immerkær), artefak kompresi 8x8, dan skor kualitas 0–100.
   - **Analisis Durasi Video**: Durasi total (`HH:MM:SS.mmm`), jumlah frame, durasi visual aktif vs statis.
   - **Analisis Warna Video**: 5 palet warna dominan (K-Means + hex + nama warna), temperatur warna (Warm/Neutral/Cool), saturasi, kecerahan, dan timeline warna.
   - **Analisis Pembahasan Video**: Transkripsi ucapan otomatis (Whisper / Faster-Whisper), kata kunci topik, segmentasi bab pembahasan, dan nada/emosi bicara.
   - **Analisis Pengguna & Aktivitasnya**: Deteksi wajah/pose/tangan (MediaPipe & OpenCV), mode kamera (Webcam Overlay vs Kamera Penuh vs Layar), konteks layar, serta timeline apa yang pengguna lakukan.
   - **Analisis Suara dalam Video**: Integrated LUFS, peak dBFS, noise floor, estimasi SNR, rasio aktivitas ucapan (Silero VAD), dan distribusi energi audio.

2. **Analisis Rekaman Audio Pengguna**:
   - Estimasi pitch fundamental ($F_0$), register suara, SNR, kecepatan bicara, transkrip referensi, ekstraksi *voiceprint* (SpeechBrain ECAPA-TDNN / MFCC+F0), serta skor kemiripan & offset sinkronisasi terhadap video.

3. **Pemisahan Suara Video Menjadi 4 Kategori**:
   - `01_suara_pengguna_bersih.wav` — Suara Pengguna
   - `02_suara_musik.wav` — Suara Musik
   - `03_suara_game.wav` — Suara Game
   - `04_suara_lainnya.wav` — Suara Lainnya

4. **Pengecekan & Isolasi Suara Bertumpuk/Ganda + Isolasi Noise**:
   - **Deduplikasi Suara Pengguna**: Mendeteksi duplikasi lintas-sumber, suara ganda/gema tertunda (koreksi adaptif echo), maupun suara bertumpuk simultan (Stereo FastICA & Harmonic-Comb Voiceprint Isolation) sehingga hanya **1 sumber suara pengguna** yang dipertahankan.
   - **Isolasi Noise**: Pemotongan hum listrik (50/60 Hz & harmoniknya), sub-bass rumble, dan spectral noise gating sehingga menghasilkan audio & video bersih (`06_audio_video_bersih_tanpa_noise.wav` dan `07_video_hasil_bersih.mp4`) beserta sampel noise yang diisolasi (`05_suara_noise_terisolasi.wav`).

## Cara Menjalankan

### 1. Menjalankan Web Dashboard Interaktif
```powershell
.venv\Scripts\python.exe main.py serve --host 127.0.0.1 --port 8000
```
Buka browser ke `http://127.0.0.1:8000` untuk mengunggah file video dan rekaman suara pengguna.

### 2. Menjalankan via Command Line (CLI)
```powershell
.venv\Scripts\python.exe main.py analyze --video path\ke\video.mp4 --user-audio path\ke\rekaman_pengguna.wav
```

Opsi tambahan CLI:
- `--separation auto|demucs|dsp`
- `--whisper auto|faster-whisper|openai-whisper|off`
- `--noise-strength 0.85`
- `--offline` (tanpa mengunduh model tambahan dari internet)

### 3. Menjalankan Pengujian Otomatis
```powershell
.venv\Scripts\python.exe -m pytest -v
```
