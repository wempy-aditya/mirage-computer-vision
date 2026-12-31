# Mirage Computer Vision

UI web lokal untuk menjalankan model visi [Mirage](https://huggingface.co/Cactus-Compute/mirage) (Cactus-Compute) melalui paket [`cactus-compute`](https://pypi.org/project/cactus-compute/). Mendukung deskripsi gambar, object detection, OCR, relasi spasial, ekstraksi terstruktur, webcam live, serta mode Game. Inferensi Mirage berjalan di mesin lokal (CPU); data hanya dikirim ke LLM cloud pada fitur yang memintanya (opsional dan dijelaskan di bawah).

## Fitur

- **Deskripsi**: scene, objek beserta bounding box dan skor, teks/OCR beserta lokasi, relasi spasial, dan reasoning.
- **Penjelasan AI (opsional, di mode Deskripsi)**: setelah Mirage selesai, ringkasan JSON hasil Mirage dikirim ke LLM cloud (OpenAI-compatible) untuk ditulis ulang menjadi penjelasan yang lebih jelas dan mudah dipahami. Gambar tidak dikirim. Tersedia pilihan bahasa jawaban; untuk bahasa selain Indonesia, LLM juga menyertakan terjemahan Bahasa Indonesianya. Dapat dimatikan lewat centang "Tampilkan Penjelasan AI" (default aktif) atau tombol "Jelaskan lagi".
- **Bacakan otomatis / Text-to-Speech (opsional, di mode Deskripsi)**: hasil penjelasan dibacakan dengan **Piper TTS neural** untuk Bahasa Indonesia — model ringan (~63 MB) yang berjalan 100% lokal di CPU, suara jauh lebih natural daripada suara browser; tidak ada teks/audio yang dikirim ke server. Bahasa lain memakai suara browser/OS (Web Speech API), dan bila Piper belum terpasang/gagal, otomatis fallback ke Web Speech. Bisa pilih suara (Piper atau suara browser), tes suara, serta putar/henti; bacaan berhenti saat pindah mode, memulai live, atau menjalankan inferensi baru. Jika Penjelasan AI dimatikan, yang dibacakan adalah ringkasan lokal dari objek dan teks yang terdeteksi.
- **Ekstraksi terstruktur**: mengisi field JSON sesuai form yang didefinisikan (enum, string, integer, dan lain-lain).
- **Webcam live**: mengambil frame dari kamera dan memprosesnya secara berkelanjutan dengan overlay kotak di atas video. Catatan: model berjalan sekitar 0.5–1 frame/detik di CPU, bukan video 30 fps.
- **Game (Tantangan Kamera)**: Mirage lokal menyuplai fakta terstruktur, LLM cloud bertindak sebagai Game Master. Kamera hanya pratinjau; satu frame diperiksa saat tombol *Periksa Frame* ditekan.
- **Output lengkap**: tab visual dengan overlay dan data, serta tab JSON mentah (salin / unduh).
- Upload gambar via klik atau drag-and-drop, plus tombol untuk mencoba gambar contoh.
- **Live Transkrip (halaman terpisah `/transcribe`)**: transkripsi suara langsung dari mikrofon ke teks dalam Bahasa Indonesia atau English (pilih manual). Berjalan 100% lokal di CPU dengan **faster-whisper `small` (int8)** — tanpa cloud, tanpa LLM. Audio hanya dikirim dari browser ke server lokal `127.0.0.1` (POST per ~1 detik) untuk ditranskripsi; teks muncul bertahap saat Anda berbicara dan difinalkan ketika berhenti sejenak. Dilengkapi penjaga keheningan (RMS + Silero VAD) agar tidak menghasilkan teks palsu saat tidak ada suara.

## Prasyarat

- Python 3.9+ (diuji pada Python 3.10, Windows x64).
- Tidak membutuhkan GPU/CUDA. Runtime dan bobot Mirage (~22 MB) diunduh otomatis pada pemakaian pertama ke cache `~/.cache/cactus`.

## Instalasi

Dari folder proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U cactus-compute piper-tts faster-whisper
```

Untuk suara neural Bahasa Indonesia (disarankan), unduh model Piper **`id_ID-news_tts-medium`** (~63 MB) ke `models/piper/`:

```powershell
New-Item -ItemType Directory -Force models\piper | Out-Null
$base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium"
Invoke-WebRequest "$base/id_ID-news_tts-medium.onnx"      -OutFile models\piper\id_ID-news_tts-medium.onnx
Invoke-WebRequest "$base/id_ID-news_tts-medium.onnx.json" -OutFile models\piper\id_ID-news_tts-medium.onnx.json
```

Tanpa model tersebut, TTS otomatis memakai suara browser (Web Speech API). Lokasi model bisa diubah lewat `TTS_MODEL_DIR` / `TTS_MODEL_FILE` (lihat `.env.example`). Bobot model tidak ikut di-commit (diabaikan `.gitignore`).

Untuk halaman **Live Transkrip** (`/transcribe`), unduh model **faster-whisper `small`** (~462 MB, satu model multibahasa untuk `id` + `en`) ke `models/whisper/faster-whisper-small/`:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small', local_dir='models/whisper/faster-whisper-small', allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.txt'])"
```

Isinya `model.bin`, `config.json`, `tokenizer.json`, dan `vocabulary.txt`. Tanpa model ini, halaman `/transcribe` menampilkan pesan bahwa STT belum tersedia (fitur lain tetap berjalan normal). Lokasi model bisa diubah lewat `STT_MODEL_DIR` (lihat `.env.example`). Bobot model tidak ikut di-commit (diabaikan `.gitignore`).

Di macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U cactus-compute piper-tts faster-whisper
```

## Menjalankan UI

```powershell
python app.py
```

Lalu buka <http://127.0.0.1:8000> (tab biasanya terbuka otomatis) untuk Mirage Vision, atau <http://127.0.0.1:8000/transcribe> untuk **Live Transkrip**. Tautan ke halaman transkrip juga tersedia di header halaman utama. Jika port sibuk, server memilih port lain (8010, 8080, dan seterusnya) dan mencetak URL-nya. Hentikan dengan `Ctrl+C`.

Opsi tambahan:

```powershell
python app.py --no-browser   # jangan buka tab otomatis
python app.py --port 8010    # paksa port
```

## Skrip CLI

Selain UI, tersedia skrip baris perintah untuk satu gambar:

```powershell
.\.venv\Scripts\python.exe describe_image.py path\ke\gambar.png
.\.venv\Scripts\python.exe describe_image.py foto.jpg --sections objects text --fields bbox
.\.venv\Scripts\python.exe describe_image.py foto.jpg --extract "{\"animal\": {\"enum\": [\"dog\", \"cat\"]}}"
```

Bahasa output Mirage: `en`, `de`, `fr`, `es`, `it`, `nl`, `pl` (belum termasuk Bahasa Indonesia). Terjemahan Bahasa Indonesia untuk deskripsi disediakan oleh LLM pada fitur Penjelasan AI (lihat `.env.example` untuk konfigurasi kunci API).

## Struktur proyek

```
app.py               Server web (library standar Python) + endpoint /api/analyze, /api/tts, /api/transcribe
index.html           Antarmuka web Mirage Vision (HTML/CSS/JS vanilla)
transcribe.html      Halaman Live Transkrip suara (mikrofon → teks lokal)
styles.css           CSS bersama untuk index.html dan transcribe.html
describe_image.py    Skrip CLI untuk inferensi satu gambar
samples/overview.png Gambar contoh untuk tombol "coba gambar contoh"
models/piper/        Bobot model Piper TTS lokal (~63 MB, tidak di-commit)
models/whisper/      Bobot model faster-whisper small (~462 MB, tidak di-commit)
```

## Privasi dan catatan

- Inferensi Mirage 100% lokal. Telemetri anonim paket dimatikan melalui `CACTUS_TELEMETRY=0` dan `DO_NOT_TRACK=1` (di-set default oleh `app.py` dan `describe_image.py`).
- **Penjelasan AI** (mode Deskripsi, opsional) mengirim ringkasan JSON hasil Mirage — bukan gambar — ke endpoint LLM cloud yang dikonfigurasi di `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). Kunci hanya disimpan di server dan tidak pernah dikirim ke browser.
- **Game mode** mengirim ringkasan JSON Mirage ke LLM cloud; gambar asli hanya dikirim bila opsi mode vision dicentang.
- **Text-to-Speech**: dengan Piper, sintesis suara berjalan 100% lokal di server `127.0.0.1` (CPU) — teks penjelasan tidak pernah meninggalkan mesin dan tidak dikirim ke layanan eksternal. Tanpa model Piper (atau untuk bahasa selain Indonesia), TTS memakai Web Speech API browser/OS, yang juga berjalan lokal di perangkat. Audio tidak disimpan ke disk.
- **Live Transkrip**: seluruh audio ditranskripsi 100% lokal di server `127.0.0.1` (CPU, faster-whisper int8) dan tidak pernah dikirim ke internet atau layanan LLM. Tidak ada audio/teks yang disimpan ke disk.
- Tanpa fitur LLM di atas, tidak ada data yang meninggalkan mesin ini.
- Mode **Deskripsi** adalah jalur paling andal (OCR dan deteksi). Kepala ekstraksi/klasifikasi pada varian kuantisasi 2-bit ini lebih lemah untuk pertanyaan global; gunakan form atau kata kunci yang sempit untuk hasil terbaik.

## Lisensi dan atribusi

Runtime dan bobot [Mirage / Cactus Compute](https://huggingface.co/Cactus-Compute/mirage) berlisensi **Apache-2.0**. Gambar contoh `samples/overview.png` berasal dari repositori model tersebut (aset publik berlisensi Apache-2.0), hak cipta milik Cactus Compute, Inc.
