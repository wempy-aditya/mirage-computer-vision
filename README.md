# Mirage Computer Vision

UI web lokal untuk menjalankan model visi [Mirage](https://huggingface.co/Cactus-Compute/mirage) (Cactus-Compute) melalui paket [`cactus-compute`](https://pypi.org/project/cactus-compute/). Mendukung deskripsi gambar, object detection, OCR, relasi spasial, ekstraksi terstruktur, serta webcam live. Semua inferensi berjalan di mesin lokal (CPU); tidak ada data yang dikirim ke server eksternal.

## Fitur

- **Deskripsi**: scene, objek beserta bounding box dan skor, teks/OCR beserta lokasi, relasi spasial, dan reasoning.
- **Ekstraksi terstruktur**: mengisi field JSON sesuai form yang didefinisikan (enum, string, integer, dan lain-lain).
- **Webcam live**: mengambil frame dari kamera dan memprosesnya secara berkelanjutan dengan overlay kotak di atas video. Catatan: model berjalan sekitar 0.5–1 frame/detik di CPU, bukan video 30 fps.
- **Output lengkap**: tab visual dengan overlay dan data, serta tab JSON mentah (salin / unduh).
- Upload gambar via klik atau drag-and-drop, plus tombol untuk mencoba gambar contoh.

## Prasyarat

- Python 3.9+ (diuji pada Python 3.10, Windows x64).
- Tidak membutuhkan GPU/CUDA. Runtime dan bobot Mirage (~22 MB) diunduh otomatis pada pemakaian pertama ke cache `~/.cache/cactus`.

## Instalasi

Dari folder proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U cactus-compute
```

Di macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U cactus-compute
```

## Menjalankan UI

```powershell
python app.py
```

Lalu buka <http://127.0.0.1:8000> (tab biasanya terbuka otomatis). Jika port sibuk, server memilih port lain (8010, 8080, dan seterusnya) dan mencetak URL-nya. Hentikan dengan `Ctrl+C`.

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

Bahasa output yang didukung model: `en`, `de`, `fr`, `es`, `it`, `nl`, `pl` (belum termasuk Bahasa Indonesia).

## Struktur proyek

```
app.py               Server web (library standar Python) + endpoint /api/analyze
index.html           Antarmuka web satu file (HTML/CSS/JS vanilla)
describe_image.py    Skrip CLI untuk inferensi satu gambar
samples/overview.png Gambar contoh untuk tombol "coba gambar contoh"
```

## Privasi dan catatan

- Inferensi 100% lokal. Telemetri anonim paket dimatikan melalui `CACTUS_TELEMETRY=0` dan `DO_NOT_TRACK=1` (di-set default oleh `app.py` dan `describe_image.py`).
- Mode **Deskripsi** adalah jalur paling andal (OCR dan deteksi). Kepala ekstraksi/klasifikasi pada varian kuantisasi 2-bit ini lebih lemah untuk pertanyaan global; gunakan form atau kata kunci yang sempit untuk hasil terbaik.

## Lisensi dan atribusi

Runtime dan bobot [Mirage / Cactus Compute](https://huggingface.co/Cactus-Compute/mirage) berlisensi **Apache-2.0**. Gambar contoh `samples/overview.png` berasal dari repositori model tersebut (aset publik berlisensi Apache-2.0), hak cipta milik Cactus Compute, Inc.
