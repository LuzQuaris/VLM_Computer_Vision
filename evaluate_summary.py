#!/usr/bin/env python3
"""
evaluate_summary.py
====================

Membaca file CSV hasil OCR (output dari ocr_plate_vlm.py) yang berkolom:
    image, ground_truth, prediction, CER_score

lalu menampilkan ringkasan evaluasi:
- Rata-rata, median, min, max CER
- Jumlah & persentase exact match (CER == 0)
- Daftar N kasus dengan CER tertinggi (paling banyak salah)

Contoh pemakaian:
    python evaluate_summary.py --input hasil_ocr.csv --top-worst 10
"""

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Ringkasan evaluasi hasil OCR plat nomor")
    parser.add_argument("--input", required=True, help="Path file CSV hasil OCR")
    parser.add_argument(
        "--top-worst", type=int, default=10, help="Jumlah kasus CER terburuk yang ditampilkan"
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    required_cols = {"image", "ground_truth", "prediction", "CER_score"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV harus memiliki kolom {required_cols}, ditemukan: {list(df.columns)}")

    n = len(df)
    if n == 0:
        print("File CSV kosong.")
        return

    exact_match = (df["ground_truth"] == df["prediction"]).sum()

    print("=== Ringkasan Evaluasi CER ===")
    print(f"Jumlah data           : {n}")
    print(f"Rata-rata CER         : {df['CER_score'].mean():.4f}")
    print(f"Median CER            : {df['CER_score'].median():.4f}")
    print(f"CER minimum           : {df['CER_score'].min():.4f}")
    print(f"CER maksimum          : {df['CER_score'].max():.4f}")
    print(f"Exact match            : {exact_match}/{n} ({100 * exact_match / n:.2f}%)")

    print(f"\n=== {args.top_worst} kasus dengan CER tertinggi ===")
    worst = df.sort_values("CER_score", ascending=False).head(args.top_worst)
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()
