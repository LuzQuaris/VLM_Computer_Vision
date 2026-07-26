#!/usr/bin/env python3
"""
ocr_plate_vlm.py
================

OCR plat nomor kendaraan menggunakan Visual Language Model (VLM) yang
dijalankan secara lokal melalui LM Studio, lalu dievaluasi dengan metrik
Character Error Rate (CER).

Cara kerja singkat
-------------------
1. LM Studio dijalankan sebagai server lokal (mode "Local Server") yang
   menyediakan endpoint kompatibel OpenAI di http://localhost:1234/v1
   dengan sebuah model multimodal yang sudah dimuat (mis. llava,
   bakllava, qwen2-vl, dsb).
2. Untuk setiap gambar pada dataset, gambar di-encode ke base64 lalu
   dikirim ke model bersama prompt instruksi OCR.
3. Jawaban model (teks plat nomor) dibersihkan (normalisasi) lalu
   dibandingkan dengan ground truth memakai CER.
4. Semua hasil (image, ground_truth, prediction, CER_score) disimpan
   ke file CSV, ditambah ringkasan statistik di akhir.

Struktur dataset yang diharapkan
---------------------------------
- Folder berisi gambar plat nomor (jpg/png/...).
- File CSV ground truth dengan minimal 2 kolom:
      image,ground_truth
      plat001.jpg,B1234XYZ
      plat002.jpg,D5678ABC
      ...

Contoh pemakaian
-----------------
    python ocr_plate_vlm.py \
        --images-dir dataset/images \
        --ground-truth dataset/ground_truth.csv \
        --output hasil_ocr.csv \
        --model llava-v1.5-7b \
        --base-url http://localhost:1234/v1

Dependensi
----------
    pip install openai pandas tqdm
"""

import argparse
import base64
import csv
import os
import re
import sys
import time
from pathlib import Path
from typing import Tuple

try:
    from openai import OpenAI
except ImportError:
    print("Modul 'openai' belum terpasang. Jalankan: pip install openai")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    # fallback sederhana jika tqdm tidak tersedia
    def tqdm(iterable, **kwargs):
        return iterable


# ---------------------------------------------------------------------
# 1. Utilitas VLM (LM Studio)
# ---------------------------------------------------------------------

DEFAULT_PROMPT = (
    "Look only at the main license plate number on this vehicle. "
    "Indonesian plates often have a small expiration date or month/year "
    "sticker below or near the plate — IGNORE that date text completely, "
    "it is not part of the plate number. "
    "Respond with ONLY the plate's letters and numbers, with no spaces, "
    "no dashes, no punctuation, and no extra words. "
    "Do not think step by step, do not reason out loud, "
    "just output the plate number directly as your entire response, "
    "for example: B1234XYZ"
)


def encode_image_to_base64(image_path: str) -> str:
    """Membaca file gambar dan mengubahnya menjadi string base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def guess_mime_type(image_path: str) -> str:
    ext = Path(image_path).suffix.lower()
    mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    return mapping.get(ext, "image/jpeg")


THINK_TAG_PATTERN = re.compile(
    r"<think>.*?</think>|<thinking>.*?</thinking>",
    re.IGNORECASE | re.DOTALL,
)


def strip_reasoning_text(text: str) -> str:
    """
    Beberapa model 'reasoning' (termasuk keluarga Gemma 4) bisa menuliskan
    proses berpikirnya di dalam tag seperti <think>...</think> sebelum
    jawaban akhir. Fungsi ini membuang blok tersebut, menyisakan jawaban
    akhir saja. Jika tidak ada tag, teks dikembalikan apa adanya.
    """
    cleaned = THINK_TAG_PATTERN.sub("", text)
    return cleaned.strip()


def query_vlm(
    client: OpenAI,
    model: str,
    image_path: str,
    prompt: str = DEFAULT_PROMPT,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    max_tokens: int = 512,
) -> str:
    """
    Mengirim satu gambar + prompt ke model multimodal melalui LM Studio
    (endpoint kompatibel OpenAI Chat Completions) dan mengembalikan teks
    jawaban model.

    max_tokens diset cukup besar (default 512) karena beberapa model,
    termasuk model 'reasoning' seperti Gemma 4, dapat menghasilkan teks
    berpikir/reasoning terlebih dahulu sebelum jawaban akhir. Jika
    max_tokens terlalu kecil, model bisa kehabisan token saat masih
    'berpikir' sehingga jawaban akhir tidak pernah muncul (hasilnya
    kosong).
    """
    b64_image = encode_image_to_base64(image_path)
    mime_type = guess_mime_type(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{b64_image}"
                    },
                },
            ],
        }
    ]

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,   # deterministik untuk tugas OCR
                max_tokens=max_tokens,
            )
            message = response.choices[0].message
            text = message.content or ""

            # Beberapa server/model menaruh reasoning di field terpisah
            # (mis. 'reasoning_content'). Field ini bukan bagian standar
            # OpenAI SDK, jadi diakses secara defensif lewat model_extra.
            if not text.strip():
                extra = getattr(message, "model_extra", None) or {}
                reasoning_fallback = extra.get("reasoning_content", "")
                if reasoning_fallback:
                    print(
                        f"  [INFO] 'content' kosong untuk {image_path}, "
                        f"model hanya mengisi reasoning_content."
                    )

            cleaned_text = strip_reasoning_text(text)
            return cleaned_text.strip()
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"  [WARN] Percobaan {attempt}/{max_retries} gagal untuk "
                  f"{image_path}: {e}")
            time.sleep(retry_delay)

    print(f"  [ERROR] Gagal memproses {image_path}: {last_error}")
    return ""


def normalize_plate_text(text: str) -> str:
    """
    Membersihkan hasil prediksi/ground truth agar perbandingan CER adil:
    - hilangkan SEMUA spasi/newline/tab (ground truth pada dataset ini
      tidak mengandung spasi sama sekali, jadi spasi apa pun dari model
      dianggap noise, bukan bagian identitas plat)
    - seragamkan ke huruf kapital
    """
    cleaned = text.strip().upper()
    cleaned = re.sub(r"\s+", "", cleaned)  # hapus semua whitespace
    return cleaned


# ---------------------------------------------------------------------
# 2. Perhitungan Character Error Rate (CER)
# ---------------------------------------------------------------------

def compute_cer(reference: str, hypothesis: str) -> Tuple[float, int, int, int, int]:
    """
    Menghitung CER antara ground truth (reference) dan prediksi (hypothesis)
    menggunakan Levenshtein edit distance pada level karakter.

    CER = (S + D + I) / N

    S = jumlah substitusi
    D = jumlah penghapusan (karakter di reference yang tidak ada di hypothesis)
    I = jumlah penyisipan (karakter ekstra di hypothesis yang tidak ada di reference)
    N = jumlah karakter pada ground truth (reference)

    Mengembalikan tuple: (cer, S, D, I, N)
    """
    ref = list(reference)
    hyp = list(hypothesis)
    n = len(ref)
    m = len(hyp)

    # dp[i][j] = edit distance minimum antara ref[:i] dan hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j - 1],  # substitusi
                    dp[i - 1][j],      # penghapusan (deletion)
                    dp[i][j - 1],      # penyisipan (insertion)
                )

    # Backtrack untuk menghitung jumlah S, D, I secara terpisah
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            I += 1
            j -= 1
        else:
            # fallback pengaman, seharusnya tidak tercapai
            break

    if n == 0:
        cer = 0.0 if m == 0 else 1.0
    else:
        cer = (S + D + I) / n

    return cer, S, D, I, n


# ---------------------------------------------------------------------
# 3. Pipeline utama
# ---------------------------------------------------------------------

def load_ground_truth(csv_path: str):
    """Membaca file CSV ground truth: kolom 'image' dan 'ground_truth'."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"image", "ground_truth"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"File ground truth harus memiliki kolom {required_cols}, "
                f"ditemukan: {reader.fieldnames}"
            )
        for row in reader:
            rows.append(row)
    return rows


def run_pipeline(
    images_dir: str,
    ground_truth_csv: str,
    output_csv: str,
    model: str,
    base_url: str,
    api_key: str,
    prompt: str,
    max_tokens: int = 512,
):
    client = OpenAI(base_url=base_url, api_key=api_key)

    gt_rows = load_ground_truth(ground_truth_csv)
    print(f"Ditemukan {len(gt_rows)} data pada ground truth.")

    results = []
    for row in tqdm(gt_rows, desc="Memproses gambar"):
        image_name = row["image"]
        ground_truth_raw = row["ground_truth"]
        image_path = os.path.join(images_dir, image_name)

        if not os.path.isfile(image_path):
            print(f"  [SKIP] File tidak ditemukan: {image_path}")
            continue

        prediction_raw = query_vlm(
            client, model, image_path, prompt, max_tokens=max_tokens
        )

        ground_truth = normalize_plate_text(ground_truth_raw)
        prediction = normalize_plate_text(prediction_raw)

        cer_score, S, D, I, N = compute_cer(ground_truth, prediction)

        results.append(
            {
                "image": image_name,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "CER_score": round(cer_score, 4),
            }
        )

    # Simpan ke CSV
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "ground_truth", "prediction", "CER_score"]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nHasil disimpan di: {output_csv}")

    # Ringkasan evaluasi
    if results:
        avg_cer = sum(r["CER_score"] for r in results) / len(results)
        exact_match = sum(
            1 for r in results if r["ground_truth"] == r["prediction"]
        )
        print("\n=== Ringkasan Evaluasi ===")
        print(f"Jumlah data dievaluasi : {len(results)}")
        print(f"Rata-rata CER          : {avg_cer:.4f}")
        print(
            f"Exact match (akurasi)  : {exact_match}/{len(results)} "
            f"({100 * exact_match / len(results):.2f}%)"
        )
    else:
        print("Tidak ada data yang berhasil diproses.")


# ---------------------------------------------------------------------
# 4. CLI
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="OCR plat nomor kendaraan dengan VLM via LM Studio + evaluasi CER"
    )
    parser.add_argument(
        "--images-dir", required=True, help="Folder berisi gambar dataset plat nomor"
    )
    parser.add_argument(
        "--ground-truth",
        required=True,
        help="Path file CSV ground truth (kolom: image, ground_truth)",
    )
    parser.add_argument(
        "--output",
        default="hasil_ocr.csv",
        help="Path file CSV output (default: hasil_ocr.csv)",
    )
    parser.add_argument(
        "--model",
        default="llava-v1.5-7b",
        help="Nama/identifier model multimodal yang dimuat di LM Studio "
        "(lihat tab 'Local Server' di LM Studio untuk nama persis)",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:1234/v1",
        help="URL endpoint server lokal LM Studio (default: http://localhost:1234/v1)",
    )
    parser.add_argument(
        "--api-key",
        default="lm-studio",
        help="API key dummy untuk LM Studio (biasanya tidak divalidasi, bebas isi apa saja)",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt instruksi yang dikirim ke VLM",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Batas maksimum token output model (naikkan jika model 'reasoning' "
        "sering menghasilkan jawaban kosong karena kehabisan token saat "
        "berpikir; default: 512)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        images_dir=args.images_dir,
        ground_truth_csv=args.ground_truth,
        output_csv=args.output,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
