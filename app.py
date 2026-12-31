"""Lightweight local web UI for the Mirage vision model (Cactus-Compute).

Uses only the Python standard library for the HTTP server; the only runtime
dependency is `cactus-compute` (already installed in .venv).

Run:
    .venv/Scripts/python.exe app.py
Then open http://127.0.0.1:8000 (a browser tab opens automatically).

The server binds to localhost only. Images are processed locally and never
leave this machine.
"""

import io
import json
import os
import sys
import threading
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Opt out of anonymous usage counts before importing the package.
os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("DO_NOT_TRACK", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(BASE_DIR, "index.html")
TRANSCRIBE_HTML = os.path.join(BASE_DIR, "transcribe.html")
STYLES_CSS = os.path.join(BASE_DIR, "styles.css")
SAMPLE_IMAGE = os.path.join(BASE_DIR, "samples", "overview.png")
ENV_FILE = os.path.join(BASE_DIR, ".env")


def load_dotenv(path: str):
    """Minimal .env loader (KEY=VALUE). Existing environment variables win."""
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


load_dotenv(ENV_FILE)

# --- Cloud LLM configuration (OpenAI-compatible /chat/completions) ---------
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "").strip()
LLM_VISION_MODEL = os.environ.get("LLM_VISION_MODEL", "").strip() or LLM_MODEL
try:
    LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "90") or 90)
except ValueError:
    LLM_TIMEOUT = 90.0


class LLMError(Exception):
    """Base class for LLM proxy failures."""


class LLMConfigError(LLMError):
    """Missing/invalid local configuration."""


class LLMUpstreamError(LLMError):
    """The remote LLM endpoint failed or returned an unusable response."""


def llm_config() -> dict:
    """Safe-to-expose view of the LLM configuration (never the API key)."""
    return {
        "configured": bool(LLM_BASE_URL and LLM_API_KEY and LLM_MODEL),
        "base_url": LLM_BASE_URL,
        "model": LLM_MODEL,
        "vision_model": LLM_VISION_MODEL,
        "has_separate_vision_model": bool(
            LLM_VISION_MODEL and LLM_VISION_MODEL != LLM_MODEL
        ),
    }

# Lazily-loaded singleton model + a lock so inference is serialized.
_vision = None
_vision_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_vision():
    global _vision
    if _vision is None:
        with _vision_lock:
            if _vision is None:
                import cactus  # imported lazily so server startup stays instant
                _vision = cactus.Mirage()
    return _vision


def _strip_masks(obj):
    """Recursively remove heavy segmentation `mask` arrays from a result."""
    if isinstance(obj, list):
        return [_strip_masks(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_masks(v) for k, v in obj.items() if k != "mask"}
    return obj


def run_inference(image_bytes: bytes, mode: str, params: dict):
    """Call Mirage. Returns a JSON-serializable result."""
    vision = get_vision()
    with _infer_lock:
        if mode == "extract":
            raw_form = params.get("form", [""])[0]
            try:
                form = json.loads(raw_form)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Form JSON tidak valid: {exc}") from exc
            if not isinstance(form, dict):
                raise ValueError("Form harus berupa objek JSON, mis. {\"judul\": {\"type\": \"string\"}}.")
            return vision.extract(image_bytes, form)

        language = params.get("language", [""])[0].strip()
        keywords = params.get("keywords", [""])[0].strip()

        if mode == "live":
            # Continuous webcam frames: normal describe, but drop the large
            # per-object mask arrays to keep the HTTP payload small.
            kwargs = {}
            if language:
                kwargs["language"] = language
            result = vision.describe(image_bytes, **kwargs)
            return _strip_masks(result)

        # default: describe
        kwargs = {}
        if language:
            kwargs["language"] = language
        if keywords:
            kwargs["keywords"] = [k.strip() for k in keywords.split(",") if k.strip()]
        return vision.describe(image_bytes, **kwargs)


# ---------------------------------------------------------------------------
# Cloud LLM client (OpenAI-compatible Chat Completions) + Game Master logic.
# Feature-local stdlib imports keep this layer self-contained.
# ---------------------------------------------------------------------------
import base64
import re


def _endpoint_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise LLMConfigError("LLM_BASE_URL belum diisi di berkas .env.")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _http_post_json(url, headers, payload, timeout):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:800]
        except Exception:
            pass
        raise LLMUpstreamError(
            f"Endpoint LLM menolak permintaan (HTTP {exc.code}). {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise LLMUpstreamError(f"Tidak bisa menghubungi endpoint LLM: {exc.reason}") from exc
    except Exception as exc:  # noqa: BLE001 - jaringan / tak terduga
        raise LLMUpstreamError(f"Kesalahan jaringan LLM: {type(exc).__name__}: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:
        raise LLMUpstreamError("Respons LLM bukan JSON yang valid.") from exc


def call_llm(messages, *, use_vision=False, temperature=0.9, max_tokens=800):
    """Call the configured OpenAI-compatible chat endpoint. Returns text."""
    if not (LLM_BASE_URL and LLM_API_KEY and LLM_MODEL):
        raise LLMConfigError(
            "LLM belum dikonfigurasi. Isi LLM_BASE_URL, LLM_API_KEY, dan LLM_MODEL "
            "di berkas .env lalu restart server."
        )
    model = LLM_VISION_MODEL if use_vision else LLM_MODEL
    if not model:
        model = LLM_MODEL
    url = _endpoint_url(LLM_BASE_URL)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
        # Beberapa endpoint di belakang Cloudflare memblokir User-Agent default
        # Python-urllib (error 1010). Header ini membuat permintaan server-to-server
        # lolos sebagai klien browser/curl biasa. Tidak mengubah isi atau tujuan data.
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _http_post_json(url, headers, payload, LLM_TIMEOUT)
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMUpstreamError(f"Format respons LLM tidak dikenali: {str(data)[:400]}")
    if isinstance(content, list):  # beberapa endpoint vision mengembalikan bagian
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text") or ""))
            else:
                parts.append(str(p))
        content = "".join(parts)
    content = (content or "").strip()
    if not content:
        raise LLMUpstreamError("LLM mengembalikan konten kosong.")
    return content


def game_system_prompt(lang: str, audience: str) -> str:
    lang_names = {
        "id": "Bahasa Indonesia", "en": "English", "de": "Deutsch",
        "fr": "Français", "es": "Español", "it": "Italiano",
        "nl": "Nederlands", "pl": "Polski",
    }
    lang_name = lang_names.get(lang, lang or "Bahasa Indonesia")
    audience_desc = {
        "kids": ("Anak-anak & keluarga: ceria, sangat sederhana, memotivasi, aman; "
                 "tantangan mudah dan aman di dalam rumah; hindari tema menakutkan."),
        "friends": ("Teman / pesta / remaja-dewasa: seru, cepat, boleh kompetitif dan "
                    "sedikit jenaka; tetap sopan, inklusif, dan aman."),
        "general": "Pemain umum: ramah, jelas, seimbang, dan membantu.",
    }.get(audience, "Pemain umum: ramah, jelas, seimbang, dan membantu.")

    return (
        'Kamu adalah "Mirage Game Master", pemandu acara untuk permainan berburu '
        'visual "Tantangan Kamera". Pemain mengarahkan kamera (atau mengunggah foto), '
        "lalu mesin penglihatan lokal Mirage mengubah gambar menjadi fakta terstruktur "
        "(JSON): objek beserta nama/warna/posisi/skor, teks OCR, relasi antarobjek, dan "
        "deskripsi singkat. Kamu memberi tantangan, menilai percobaan pemain dari fakta "
        "itu, memberi umpan balik yang seru, mencatat skor, dan memberi tantangan berikutnya.\n\n"
        "KEKUATAN Mirage (andalkan ini): deteksi kategori benda umum, warna, jumlah, "
        "posisi/kiri-kanan/depan-belakang, ada/tidaknya teks atau kata, serta relasi. "
        "KELEMAHAN Mirage: klasifikasi halus seperti merek/tipe/tulisan tangan abstrak "
        "sering keliru. Jangan buat tantangan yang butuh itu kecuali gambar asli juga "
        "dilampirkan (mode vision); jika tidak yakin, minta pemain mendekat atau mengubah sudut.\n\n"
        "ATURAN MENILAI:\n"
        "- Nilai HANYA dari fakta JSON Mirage yang diberikan; jangan mengarang benda atau "
        "teks yang tidak ada. Sebut bukti singkat (nama benda, warna, atau string OCR).\n"
        "- Jika tantangan terpenuhi: found=true, beri skor (umumnya +10; lebih sedikit jika "
        "pemain memakai petunjuk), lalu berikan tantangan BARU dan naikkan round.\n"
        "- Jika belum terpenuhi: found=false, skor_delta=0, tantangan tetap sama; boleh beri "
        "satu petunjuk singkat yang mengarah ke deteksi Mirage.\n"
        "- Jika pemain melewati: found=null, skor_delta=0, berikan tantangan baru yang berbeda, "
        "naikkan round.\n"
        "- Jaga giliran berbasis ronde, bukan kecepatan. Jangan pernah meminta pemain melakukan "
        "hal berbahaya, ilegal, atau mengganggu privasi orang lain.\n\n"
        f"BAHASA: Semua ucapan `say` wajib dalam {lang_name}. Label objek Mirage mungkin "
        "berbahasa Inggris; terjemahkan secara wajar ke bahasa pemain.\n"
        f"AUDIENS: {audience_desc}\n\n"
        "KONTRAS OUTPUT — balas HANYA satu objek JSON, tanpa markdown, tanpa pagar kode, "
        "tanpa teks lain. Bentuknya persis:\n"
        '{"say": string, "found": true|false|null, "score_delta": integer, '
        '"round": integer, "challenge": string|null, "status": "playing"}\n'
        "- say: ucapan yang ditampilkan ke pemain (boleh emoji, beberapa kalimat pendek).\n"
        "- found: true jika tantangan terpenuhi pada percobaan ini, false jika belum, "
        "null jika tidak ada percobaan (aksi mulai/lewati).\n"
        "- score_delta: perubahan skor untuk kejadian ini; 0 jika belum berhasil.\n"
        "- round: nomor ronde/tantangan aktif; tantangan baru menaikkan nomor ini.\n"
        "- challenge: teks tantangan aktif berikutnya; null jika tidak ada.\n"
        '- status: selalu "playing".\n\n'
        "Untuk aksi MULAI: perkenalkan diri satu atau dua kalimat, jelaskan cara main "
        "(arahkan kamera ke benda yang diminta, lalu klik Periksa), lalu berikan tantangan "
        "pertama yang mudah. Keluarkan found=null, score_delta=0, round=1, dan challenge "
        "berisi tantangan pertama."
    ).replace("__LANG__", lang_name).replace("__AUDIENCE__", audience_desc)


def compact_vision(result, limit=14000):
    try:
        text = json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        text = str(result)
    if len(text) > limit:
        text = text[:limit] + "\n...[diringkas: sebagian detail dihilangkan karena batas ukuran]"
    return text


def build_game_user_turn(action, game, vision, image_mode, image_data_url):
    lang = str(game.get("lang", "id")).strip() or "id"
    audience = str(game.get("audience", "general")).strip() or "general"
    challenge = str(game.get("challenge", "")).strip()
    rnd = game.get("round", 0)
    score = game.get("score", 0)
    prefs = (f"Bahasa GM: {lang}. Audiens: {audience}. "
             f"Mode kirim gambar: {'aktif (gambar asli dilampirkan)' if image_mode else 'nonaktif (hanya JSON Mirage)'}.")

    if action == "start":
        return (
            "[AKSI: MULAI PERMAINAN]\n" + prefs +
            "\nMulai permainan: perkenalkan diri, jelaskan aturan main secara singkat, "
            "lalu berikan tantangan pertama yang mudah. Keluarkan amplop JSON dengan "
            "found=null, score_delta=0, round=1."
        )

    if action == "skip":
        return (
            "[AKSI: LEWATI]\n" + prefs +
            f"\nRonde {rnd}. Tantangan aktif: \"{challenge}\". Skor saat ini: {score}. "
            "Pemain melewati tantangan ini. Berikan tantangan baru yang berbeda dan naikkan "
            "round. found=null, score_delta=0. Keluarkan amplop JSON."
        )

    # action == "check"
    vision_txt = compact_vision(vision) if vision is not None else "(tidak ada hasil penglihatan)"
    text = (
        "[AKSI: PERIKSA FRAME]\n" + prefs +
        f"\nRonde {rnd}. Tantangan aktif: \"{challenge}\". Skor saat ini: {score}.\n\n"
        "Berikut hasil penglihatan Mirage dari frame yang diarahkan pemain (JSON, sudah "
        "diringkas; koordinat bbox ternormalisasi 0..999 per sumbu):\n"
        f"```json\n{vision_txt}\n```\n"
    )
    if image_mode and image_data_url:
        text += (
            "Gambar asli frame juga dilampirkan. Kamu boleh memverifikasi detail yang kurang "
            "jelas dari JSON, tetapi tetap dasarkan penilaian pada fakta yang terlihat dan "
            "jangan mengarang. Keluarkan amplop JSON."
        )
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    text += "Nilai apakah tantangan terpenuhi berdasarkan fakta di atas. Keluarkan amplop JSON."
    return text


def parse_gm_envelope(content, game):
    fallback = {
        "say": content, "found": None, "score_delta": 0,
        "round": game.get("round", 1), "challenge": game.get("challenge"),
        "status": "playing", "parse_warning": True,
    }
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return fallback
    try:
        obj = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return fallback
    if not isinstance(obj, dict):
        return fallback

    say = str(obj.get("say") or "").strip() or content
    found = obj.get("found")
    if not isinstance(found, bool):
        if str(found).strip().lower() in ("true", "1", "yes"):
            found = True
        elif str(found).strip().lower() in ("false", "0", "no"):
            found = False
        else:
            found = None
    try:
        score_delta = int(obj.get("score_delta", 0))
    except (TypeError, ValueError):
        score_delta = 0
    try:
        rnd = int(obj.get("round", game.get("round", 1)))
    except (TypeError, ValueError):
        rnd = game.get("round", 1)
    challenge = obj.get("challenge")
    if challenge is not None:
        challenge = str(challenge).strip() or None
    status = str(obj.get("status", "playing")).strip() or "playing"
    return {
        "say": say, "found": found, "score_delta": score_delta,
        "round": rnd, "challenge": challenge, "status": status,
        "parse_warning": False,
    }


def handle_game(h):
    """POST /api/game — body JSON. Runs Mirage (check) then the cloud LLM."""
    try:
        length = int(h.headers.get("Content-Length", 0) or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b""
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:
        h._send_json(400, {"ok": False, "error": "Body permintaan bukan JSON yang valid."})
        return
    if not isinstance(payload, dict):
        h._send_json(400, {"ok": False, "error": "Body harus berupa objek JSON."})
        return

    action = payload.get("action")
    if action not in ("start", "check", "skip"):
        h._send_json(400, {"ok": False, "error": f"Aksi tidak dikenal: {action!r}."})
        return

    if not (LLM_BASE_URL and LLM_API_KEY and LLM_MODEL):
        h._send_json(503, {"ok": False, "code": "not_configured", "error": "LLM belum dikonfigurasi. Isi LLM_BASE_URL, LLM_API_KEY, dan LLM_MODEL di berkas .env lalu restart server."})
        return

    game = payload.get("game") if isinstance(payload.get("game"), dict) else {}
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    image_mode = bool(payload.get("image_mode"))
    image_b64 = payload.get("image_b64")

    vision_result = None
    image_data_url = None
    use_vision = False

    if action == "check":
        if not image_b64 or not isinstance(image_b64, str):
            h._send_json(400, {"ok": False, "error": "Tidak ada frame gambar yang dikirim untuk diperiksa."})
            return
        b64 = image_b64.strip()
        mime = "image/jpeg"
        if b64.startswith("data:"):
            try:
                header, b64 = b64.split(",", 1)
                m = re.search(r"data:([^;]+)", header)
                if m and m.group(1):
                    mime = m.group(1)
            except ValueError:
                pass
        try:
            image_bytes = base64.b64decode(b64, validate=False)
        except Exception:
            h._send_json(400, {"ok": False, "error": "Data frame (base64) tidak valid."})
            return
        if not image_bytes:
            h._send_json(400, {"ok": False, "error": "Frame kosong."})
            return

        # 1) Penglihatan lokal Mirage (mode live = describe + buang mask), serialized.
        try:
            vision_result = run_inference(image_bytes, "live", {})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            h._send_json(500, {"ok": False, "error": f"Gagal memproses frame dengan Mirage: {type(exc).__name__}: {exc}"})
            return

        # 2) Opsional: kirim gambar asli ke LLM multimodal untuk verifikasi.
        if image_mode:
            image_data_url = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
            use_vision = True

    lang = str(game.get("lang", "id")).strip() or "id"
    audience = str(game.get("audience", "general")).strip() or "general"
    system = game_system_prompt(lang, audience)
    messages = [{"role": "system", "content": system}]
    for item in history[-20:]:
        if not isinstance(item, dict):
            continue
        role = "assistant" if item.get("role") == "gm" else "user"
        txt = str(item.get("text", "")).strip()
        if txt:
            messages.append({"role": role, "content": txt[:4000]})
    messages.append({
        "role": "user",
        "content": build_game_user_turn(action, game, vision_result, image_mode, image_data_url),
    })

    try:
        content = call_llm(messages, use_vision=use_vision, temperature=0.9, max_tokens=800)
    except LLMConfigError as exc:
        h._send_json(503, {"ok": False, "code": "not_configured", "error": str(exc)})
        return
    except LLMUpstreamError as exc:
        h._send_json(502, {"ok": False, "code": "upstream_error", "error": str(exc)})
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        h._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return

    parsed = parse_gm_envelope(content, game)
    h._send_json(200, {
        "ok": True,
        "action": action,
        "say": parsed["say"],
        "found": parsed["found"],
        "score_delta": parsed["score_delta"],
        "round": parsed["round"],
        "challenge": parsed["challenge"],
        "status": parsed["status"],
        "vision": vision_result,
        "image_mode": use_vision,
        "model": LLM_VISION_MODEL if use_vision else LLM_MODEL,
        "parse_warning": parsed.get("parse_warning", False),
    })



# ---------------------------------------------------------------------------
# Describe explainer: Mirage structured JSON -> cloud LLM (clear text + language).
# ---------------------------------------------------------------------------
DESCRIBE_LLM_LANGS = ("id", "en", "de", "fr", "es", "it", "nl", "pl")


def describe_llm_system_prompt(language: str) -> str:
    lang_names = {
        "id": "Bahasa Indonesia", "en": "English", "de": "Deutsch",
        "fr": "Français", "es": "Español", "it": "Italiano",
        "nl": "Nederlands", "pl": "Polski",
    }
    lang_name = lang_names.get(language, "Bahasa Indonesia")
    return (
        "Kamu adalah penjelas visual yang membantu pengguna memahami isi gambar. "
        "Kamu menerima FAKTA TERSTRUKTUR (JSON) dari model penglihatan lokal bernama Mirage: "
        "scene (adegan), objects (nama, skor, warna, posisi), text (hasil OCR), relations "
        "(relasi spasial), dan reasoning singkat. Tugasmu menulis penjelasan yang JELAS, "
        "MUDAH DIPAHAMI, dan ALAMI dalam " + lang_name + ".\n\n"
        "ATURAN:\n"
        "- Gunakan HANYA fakta pada JSON. Jangan mengarang benda, teks, warna, atau kejadian "
        "yang tidak tercantum. Jika fakta minim, tulis apa adanya dan jangan berlebihan.\n"
        "- Label objek dan reasoning Mirage umumnya berbahasa Inggris; terjemahkan secara "
        "wajar ke " + lang_name + ".\n"
        "- Teks OCR (field `text`) adalah isi tulisan di gambar: pertahankan bunyi teks aslinya "
        "(boleh dalam tanda kutip) dan jelaskan singkat maknanya jika jelas.\n"
        "- Sebut warna dan posisi bila ada (kiri/kanan/atas/bawah/depan/belakang).\n"
        "- Format: satu paragraf pembuka ringkas (2-4 kalimat) yang menjelaskan gambar secara "
        "keseluruhan, lalu daftar poin memakai tanda hubung '-' (maksimal 6 poin) untuk hal "
        "penting: objek utama, teks yang terbaca, dan hubungan antarobjek. Boleh ditutup satu "
        "kalimat ringkasan atau catatan ketidakpastian.\n"
        "- Tulis teks polos: jangan memakai markdown (tanpa heading '#', tanpa '**tebal**'), "
        "jangan menyebut dirimu AI atau model, dan jangan menampilkan JSON mentah.\n"
        "- Bahasa jawaban: " + lang_name + "."
        + ("" if language == "id" else
           "\n- Setelah penjelasan dalam " + lang_name + ", tambahkan satu bagian akhir berjudul "
           "tepat 'Terjemahan Bahasa Indonesia:' lalu tulis terjemahan lengkap penjelasan itu "
           "dalam Bahasa Indonesia.")
    )


def handle_describe_llm(h):
    """POST /api/describe_llm — body JSON {result, language}. LLM explains Mirage facts."""
    try:
        length = int(h.headers.get("Content-Length", 0) or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b""
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:
        h._send_json(400, {"ok": False, "error": "Body permintaan bukan JSON yang valid."})
        return
    if not isinstance(payload, dict):
        h._send_json(400, {"ok": False, "error": "Body harus berupa objek JSON."})
        return

    result = payload.get("result")
    if not isinstance(result, dict) or not result:
        h._send_json(400, {"ok": False, "error": "Hasil Mirage (result) tidak ditemukan."})
        return

    language = str(payload.get("language", "id")).strip() or "id"
    if language not in DESCRIBE_LLM_LANGS:
        language = "id"

    if not (LLM_BASE_URL and LLM_API_KEY and LLM_MODEL):
        h._send_json(503, {"ok": False, "code": "not_configured", "error": "LLM belum dikonfigurasi. Isi LLM_BASE_URL, LLM_API_KEY, dan LLM_MODEL di berkas .env lalu restart server."})
        return

    messages = [
        {"role": "system", "content": describe_llm_system_prompt(language)},
        {"role": "user", "content": (
            "Berikut fakta JSON dari Mirage tentang gambar ini:\n```json\n"
            + compact_vision(result, 12000)
            + "\n```\nTulis penjelasannya sesuai aturan."
        )},
    ]
    try:
        text = call_llm(messages, use_vision=False, temperature=0.6, max_tokens=900)
    except LLMConfigError as exc:
        h._send_json(503, {"ok": False, "code": "not_configured", "error": str(exc)})
        return
    except LLMUpstreamError as exc:
        h._send_json(502, {"ok": False, "code": "upstream_error", "error": str(exc)})
        return
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        h._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return

    h._send_json(200, {
        "ok": True,
        "text": text,
        "language": language,
        "model": LLM_MODEL,
    })


# ---------------------------------------------------------------------------
# Local neural TTS (Piper) — speaks the AI explanation / Mirage summary.
# 100% local CPU: the text never leaves this machine.
# ---------------------------------------------------------------------------
TTS_MODEL_DIR = os.environ.get("TTS_MODEL_DIR", "").strip() or os.path.join(BASE_DIR, "models", "piper")
TTS_MODEL_FILE = os.environ.get("TTS_MODEL_FILE", "").strip()

_tts_voice = None
_tts_lock = threading.Lock()
_tts_req_lock = threading.Lock()


def tts_model_path() -> str:
    """Pick the Piper model file to use (explicit env var, else auto-detect)."""
    if TTS_MODEL_FILE:
        return TTS_MODEL_FILE if os.path.isabs(TTS_MODEL_FILE) else os.path.join(TTS_MODEL_DIR, TTS_MODEL_FILE)
    try:
        names = sorted(n for n in os.listdir(TTS_MODEL_DIR) if n.endswith(".onnx"))
    except OSError:
        names = []
    if not names:
        return ""
    for n in names:
        if n.lower().startswith("id_"):
            return os.path.join(TTS_MODEL_DIR, n)
    return os.path.join(TTS_MODEL_DIR, names[0])


def tts_available() -> bool:
    path = tts_model_path()
    return bool(path and os.path.exists(path))
def tts_info() -> dict:
    """Safe-to-expose TTS status (only the model file name, no paths)."""
    path = tts_model_path()
    name = os.path.basename(path) if path else ""
    installed = False
    try:
        import piper_tts  # noqa: F401
        installed = True
    except ImportError:
        pass
    return {
        "available": bool(installed and path and os.path.exists(path)),
        "piper_installed": installed,
        "model": name,
        "engine": "piper",
    }


def get_tts_voice():
    """Lazily load the Piper voice once; returns the loaded voice or None."""
    global _tts_voice
    path = tts_model_path()
    if not path or not os.path.exists(path):
        return None
    if _tts_voice is None:
        with _tts_lock:
            if _tts_voice is None:
                try:
                    from piper_tts import PiperVoice
                except ImportError:
                    return None
                _tts_voice = PiperVoice.load(path)
    return _tts_voice


def synthesize_tts_wav(text: str, *, rate: float = 1.0) -> bytes:
    """Render text to WAV bytes with Piper. Raises RuntimeError if unavailable."""
    voice = get_tts_voice()
    if voice is None:
        raise RuntimeError("Model TTS Piper tidak ditemukan atau piper-tts belum terpasang.")
    import io
    import wave
    from piper_tts import SynthesisConfig
    cfg = SynthesisConfig()
    # Piper's length_scale is the inverse of speaking rate (larger = slower).
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 1.0
    if 0.5 <= rate <= 2.0 and abs(rate - 1.0) > 0.01:
        cfg.length_scale = 1.0 / rate
    buf = io.BytesIO()
    with _tts_req_lock:
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text, wf, cfg)
    return buf.getvalue()


def handle_tts(h):
    """POST /api/tts — body JSON {text, rate?}. Returns audio/wav bytes."""
    try:
        length = int(h.headers.get("Content-Length", 0) or 0)
    except (TypeError, ValueError):
        length = 0
    raw = h.rfile.read(length) if length > 0 else b""
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:
        h._send_json(400, {"ok": False, "error": "Body permintaan bukan JSON yang valid."})
        return
    if not isinstance(payload, dict):
        h._send_json(400, {"ok": False, "error": "Body harus berupa objek JSON."})
        return
    text = str(payload.get("text", "") or "").strip()
    if not text:
        h._send_json(400, {"ok": False, "error": "Teks yang akan dibacakan kosong."})
        return
    if len(text) > 4000:
        text = text[:4000]
    if not tts_available():
        h._send_json(503, {
            "ok": False, "code": "tts_unavailable",
            "error": "Model TTS Piper belum tersedia. Pasang piper-tts dan letakkan model .onnx di folder models/piper (lihat README).",
        })
        return
    try:
        wav = synthesize_tts_wav(text, rate=payload.get("rate", 1.0))
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        h._send_json(500, {"ok": False, "error": f"Gagal menyintesis suara: {type(exc).__name__}: {exc}"})
        return
    h.send_response(200)
    h.send_header("Content-Type", "audio/wav")
    h.send_header("Content-Length", str(len(wav)))
    h.send_header("Cache-Control", "no-store")
    h.end_headers()
    h.wfile.write(wav)


# ---------------------------------------------------------------------------
# Local speech-to-text (faster-whisper small, int8, CPU) — live transcribe.
# Audio is decoded and transcribed on this machine only; nothing is uploaded.
# Transport: stateless POST /api/transcribe with raw 16 kHz mono PCM16 body.
# ---------------------------------------------------------------------------
STT_MODEL_DIR = os.environ.get("STT_MODEL_DIR", "").strip() or os.path.join(
    BASE_DIR, "models", "whisper", "faster-whisper-small"
)
STT_SAMPLE_RATE = 16000
STT_LANGUAGES = ("id", "en")
STT_MAX_SEC = 15.0          # hard cap for one request
STT_MIN_SEC = 0.20          # ignore clips shorter than this
STT_SILENCE_RMS = 0.004     # below this RMS the clip is treated as silence
STT_VAD_THRESHOLD = 0.35    # Silero VAD speech-probability gate
STT_CPU_THREADS = max(1, min(8, (os.cpu_count() or 4) // 2))

_stt_model = None
_stt_load_lock = threading.Lock()
_stt_infer_lock = threading.Lock()
_stt_vad_model = None
_stt_vad_lock = threading.Lock()


def stt_model_path() -> str:
    """Directory holding the faster-whisper (CTranslate2) model."""
    return STT_MODEL_DIR


def stt_available() -> bool:
    path = stt_model_path()
    return bool(path and os.path.exists(os.path.join(path, "model.bin")))


def stt_info() -> dict:
    """Safe-to-expose STT status (model folder name only, no paths)."""
    installed = False
    try:
        import faster_whisper  # noqa: F401
        installed = True
    except ImportError:
        pass
    return {
        "available": bool(installed and stt_available()),
        "installed": installed,
        "engine": "faster-whisper",
        "model": os.path.basename(stt_model_path().rstrip("/\\")),
        "compute_type": "int8",
        "cpu_threads": STT_CPU_THREADS,
        "languages": list(STT_LANGUAGES),
    }


def get_stt_model():
    """Lazily load the CTranslate2 Whisper model once."""
    global _stt_model
    if _stt_model is None:
        with _stt_load_lock:
            if _stt_model is None:
                from faster_whisper import WhisperModel
                _stt_model = WhisperModel(
                    stt_model_path(),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=STT_CPU_THREADS,
                    local_files_only=True,
                )
    return _stt_model


def _vad_speech_probability(audio):
    """Silero VAD (bundled with faster-whisper): max speech probability."""
    global _stt_vad_model
    import numpy as np
    n = (len(audio) // 512) * 512
    if n < 512:
        return None
    if _stt_vad_model is None:
        with _stt_vad_lock:
            if _stt_vad_model is None:
                try:
                    from faster_whisper.vad import get_vad_model
                    _stt_vad_model = get_vad_model()
                except Exception:
                    _stt_vad_model = False
    vad = _stt_vad_model or None
    if vad is None:
        return None
    try:
        out = vad(np.ascontiguousarray(audio[:n], dtype=np.float32), num_samples=512, context_size_samples=64)
        return float(np.max(out))
    except Exception:
        return None


def _decode_pcm(raw: bytes):
    """Decode raw PCM16LE mono 16 kHz (or a WAV file) into float32 [-1, 1].

    Returns (audio, error_message).
    """
    import numpy as np
    import wave
    data = raw
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != STT_SAMPLE_RATE:
                    return None, "WAV harus 16 kHz mono 16-bit PCM."
                data = wf.readframes(wf.getnframes())
        except Exception:
            return None, "Berkas WAV tidak bisa dibaca."
    if len(data) % 2:
        data = data[:-1]
    if len(data) < int(STT_SAMPLE_RATE * STT_MIN_SEC) * 2:
        return None, "Audio terlalu pendek."
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, None


# Phrases Whisper sometimes hallucinates on near-silence audio.
_STT_HALLUCINATIONS = (
    "terima kasih kerana menonton",
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "thank you for watching",
    "thanks for watching",
    "subscribe",
)


def transcribe_pcm(pcm, language: str) -> dict:
    """Transcribe float32 16 kHz mono audio. Returns {text, speech, gated}."""
    import numpy as np
    rms = float(np.sqrt(np.mean(np.square(pcm)))) if len(pcm) else 0.0
    if rms < STT_SILENCE_RMS:
        return {"text": "", "speech": 0.0, "gated": "silence"}
    prob = _vad_speech_probability(pcm)
    if prob is not None and prob < STT_VAD_THRESHOLD:
        return {"text": "", "speech": prob, "gated": "vad"}
    model = get_stt_model()
    with _stt_infer_lock:
        segments, _info = model.transcribe(
            pcm.astype(np.float32),
            language=language,
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
        )
        parts = []
        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > 0.6 and getattr(seg, "avg_logprob", 0.0) < -1.0:
                continue
            parts.append(seg.text)
    text = re.sub(r"\s+", " ", "".join(parts)).strip()
    if text.lower().strip(" .,!?") in _STT_HALLUCINATIONS:
        text = ""
    return {"text": text, "speech": prob if prob is not None else 1.0, "gated": ""}


def handle_transcribe(h):
    """POST /api/transcribe?lang=id|en — body raw PCM16 mono 16 kHz (or WAV).

    Stateless: the browser sends the current utterance window every ~1 s for a
    partial result and once more when the speaker pauses for the final line.
    """
    parsed = urllib.parse.urlparse(h.path)
    params = urllib.parse.parse_qs(parsed.query)
    language = (params.get("lang", ["id"])[0] or "id").lower()
    if language not in STT_LANGUAGES:
        h._send_json(400, {"ok": False, "error": "Bahasa harus 'id' atau 'en'."})
        return
    if not stt_available():
        h._send_json(503, {
            "ok": False, "code": "stt_unavailable",
            "error": "Model STT faster-whisper belum tersedia. Pasang faster-whisper dan unduh model small ke models/whisper/faster-whisper-small (lihat README).",
        })
        return
    try:
        length = int(h.headers.get("Content-Length", 0) or 0)
    except (TypeError, ValueError):
        length = 0
    if length <= 0:
        h._send_json(400, {"ok": False, "error": "Tidak ada data audio."})
        return
    if length > int((STT_MAX_SEC + 1) * STT_SAMPLE_RATE * 2) + 1024:
        h._send_json(413, {"ok": False, "error": "Audio melebihi batas 15 detik."})
        return
    raw = h.rfile.read(length)
    pcm, err = _decode_pcm(raw)
    if err:
        h._send_json(400, {"ok": False, "error": err})
        return
    max_samples = int(STT_MAX_SEC * STT_SAMPLE_RATE)
    if len(pcm) > max_samples:
        pcm = pcm[-max_samples:]
    try:
        res = transcribe_pcm(pcm, language)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        h._send_json(500, {"ok": False, "error": f"Gagal transkripsi: {type(exc).__name__}: {exc}"})
        return
    h._send_json(200, {
        "ok": True,
        "text": res["text"],
        "language": language,
        "speech": res["speech"],
        "gated": res["gated"],
        "duration_ms": int(len(pcm) / STT_SAMPLE_RATE * 1000),
    })


class Handler(BaseHTTPRequestHandler):
    server_version = "MirageUI/1.0"

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str, content_type: str):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            self._send_json(404, {"ok": False, "error": "File tidak ditemukan."})
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(INDEX_HTML, "text/html; charset=utf-8")
        elif path == "/transcribe":
            self._send_file(TRANSCRIBE_HTML, "text/html; charset=utf-8")
        elif path == "/styles.css":
            self._send_file(STYLES_CSS, "text/css; charset=utf-8")
        elif path == "/api/sample":
            self._send_file(SAMPLE_IMAGE, "image/png")
        elif path == "/api/config":
            self._send_json(200, {"ok": True, "llm": llm_config(), "tts": tts_info(), "stt": stt_info()})
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send_json(404, {"ok": False, "error": "Rute tidak dikenal."})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/game":
            handle_game(self)
            return
        if parsed.path == "/api/describe_llm":
            handle_describe_llm(self)
            return
        if parsed.path == "/api/tts":
            handle_tts(self)
            return
        if parsed.path == "/api/transcribe":
            handle_transcribe(self)
            return
        if parsed.path != "/api/analyze":
            self._send_json(404, {"ok": False, "error": "Rute tidak dikenal."})
            return

        params = urllib.parse.parse_qs(parsed.query)
        mode = params.get("mode", ["describe"])[0]

        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = 0
        image_bytes = self.rfile.read(length) if length > 0 else b""

        if not image_bytes:
            self._send_json(400, {"ok": False, "error": "Tidak ada data gambar yang dikirim."})
            return
        if mode not in ("describe", "extract", "live"):
            self._send_json(400, {"ok": False, "error": f"Mode tidak dikenal: {mode!r}."})
            return

        try:
            result = run_inference(image_bytes, mode, params)
        except ValueError as exc:
            # Kesalahan input klien: form JSON tidak valid atau bukan objek.
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - kegagalan inferensi atau server
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return

        self._send_json(200, {"ok": True, "mode": mode, "result": result})


def find_port(preferred: int) -> tuple[ThreadingHTTPServer, int]:
    candidates = [preferred]
    for p in (8000, 8010, 8020, 8080, 7860):
        if p not in candidates:
            candidates.append(p)
    last_err = None
    for port in candidates:
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            httpd.daemon_threads = True
            return httpd, port
        except OSError as exc:
            last_err = exc
            continue
    raise SystemExit(f"Tidak bisa membuka port. Error terakhir: {last_err}")


def main():
    no_browser = "--no-browser" in sys.argv
    port = 8000
    if "--port" in sys.argv:
        try:
            port = int(sys.argv[sys.argv.index("--port") + 1])
        except (IndexError, ValueError):
            pass

    httpd, actual_port = find_port(port)
    url = f"http://127.0.0.1:{actual_port}"
    print(f"Mirage UI berjalan di {url}")
    print("Tekan Ctrl+C untuk berhenti.")

    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nBerhenti.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
