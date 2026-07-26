# OCR Plat Nomor Kendaraan dengan VLM (LM Studio) + Evaluasi CER

Program ini melakukan OCR pada gambar plat nomor kendaraan menggunakan
Visual Language Model (VLM) multimodal (mis. LLaVA, BakLLaVA, Qwen2-VL,
dsb.) yang dijalankan secara lokal lewat **LM Studio**, kemudian
mengevaluasi hasilnya dengan metrik **Character Error Rate (CER)**.

## 1. Persiapan

### a. Install dependensi Python
```bash
pip install -r requirements.txt
```

### b. Siapkan LM Studio
1. Buka LM Studio, unduh model multimodal (contoh: `llava-v1.5-7b`,
   `bakllava`, atau model VLM lain yang didukung).
2. Buka tab **Local Server**, muat model tersebut, lalu jalankan server
   (defaultnya di `http://localhost:1234/v1`).
3. Catat nama/identifier model yang tertera — nama ini dipakai pada
   argumen `--model`.

### c. Siapkan dataset
- Folder berisi gambar plat nomor (`.jpg`, `.png`, dst).
- File CSV ground truth dengan format seperti `ground_truth_contoh.csv`:
  ```csv
  image,ground_truth
  plat001.jpg,B1234XYZ
  plat002.jpg,D5678ABC
  ```

## 2. Menjalankan OCR + evaluasi CER

```bash
python ocr_plate_vlm.py \
    --images-dir dataset/images \
    --ground-truth dataset/ground_truth.csv \
    --output hasil_ocr.csv \
    --model llava-v1.5-7b \
    --base-url http://localhost:1234/v1
```

Argumen yang tersedia:

| Argumen           | Wajib | Default                     | Keterangan                                   |
|--------------------|:-----:|------------------------------|-----------------------------------------------|
| `--images-dir`     | ya    | -                             | Folder gambar dataset                        |
| `--ground-truth`   | ya    | -                             | Path CSV ground truth                        |
| `--output`         | tidak | `hasil_ocr.csv`               | Path CSV hasil prediksi + CER                |
| `--model`          | tidak | `llava-v1.5-7b`                | Nama model yang dimuat di LM Studio          |
| `--base-url`       | tidak | `http://localhost:1234/v1`     | Endpoint server LM Studio                     |
| `--api-key`        | tidak | `lm-studio`                    | API key dummy (LM Studio biasanya tidak cek) |
| `--prompt`         | tidak | prompt default OCR              | Prompt instruksi ke VLM                      |

Program akan menghasilkan file CSV dengan kolom:

```
image, ground_truth, prediction, CER_score
```

serta mencetak ringkasan (rata-rata CER, jumlah exact match) di terminal.

## 3. Analisis lebih lanjut (opsional)

Untuk melihat ringkasan statistik lebih lengkap dan daftar kasus dengan
CER terburuk dari file hasil:

```bash
python evaluate_summary.py --input hasil_ocr.csv --top-worst 10
```

## 4. Tentang metrik CER

```
CER = (S + D + I) / N
```
- **S** = jumlah karakter yang salah substitusi
- **D** = jumlah karakter yang terhapus (ada di ground truth, hilang di prediksi)
- **I** = jumlah karakter yang tersisipkan (ada di prediksi, tidak ada di ground truth)
- **N** = jumlah karakter pada ground truth

Dihitung menggunakan algoritma **Levenshtein edit distance** pada level
karakter (implementasi dynamic programming ada di fungsi `compute_cer`
pada `ocr_plate_vlm.py`), dengan backtracking untuk memisahkan jumlah
substitusi, penghapusan, dan penyisipan secara akurat — bukan sekadar
total edit distance.

Semakin kecil nilai CER (mendekati 0), semakin akurat hasil OCR.
CER = 0 berarti prediksi identik dengan ground truth.

## 5. Struktur file

```
plat_ocr/
├── ocr_plate_vlm.py        # Skrip utama: OCR via VLM + hitung CER + simpan CSV
├── evaluate_summary.py     # Skrip ringkasan statistik dari CSV hasil
├── ground_truth_contoh.csv # Contoh format file ground truth
├── requirements.txt
└── README.md
```

## 6. Catatan

- Pastikan LM Studio server sudah berjalan sebelum menjalankan skrip.
- Gunakan `temperature=0.0` (sudah diset di kode) agar hasil OCR lebih
  konsisten/deterministik.
- Untuk dataset besar, pertimbangkan menambah jeda (`retry_delay`) atau
  menjalankan secara batch agar tidak membebani server lokal secara
  berlebihan.
- Normalisasi teks (huruf kapital, rapikan spasi) diterapkan sebelum
  perhitungan CER agar perbandingan lebih adil; sesuaikan fungsi
  `normalize_plate_text` bila format plat nomor Anda berbeda.
