#!/usr/bin/env python3
"""
generate_ground_truth.py
=========================

Dataset "Indonesian License Plate Recognition Dataset" menyimpan ground
truth dalam format YOLO per-karakter, BUKAN teks plat langsung:

    classes.names          -> daftar karakter (baris ke-i = class_id i)
    images/{train,val,test}/*.jpg
    label/{train,val,test}/*.txt   -> satu baris per karakter terdeteksi:
                                        class_id x_center y_center w h
                                        (semua ternormalisasi 0..1)

Skrip ini membaca setiap file label, memetakan class_id -> karakter lewat
classes.names, lalu MENGURUTKAN karakter dari kiri ke kanan berdasarkan
x_center untuk merekonstruksi teks plat nomor yang sebenarnya. Hasilnya
disimpan sebagai ground_truth.csv dengan kolom: image, ground_truth
(format yang dibutuhkan oleh ocr_plate_vlm.py).

Cara pakai
----------
    python generate_ground_truth.py \
        --dataset-dir "Indonesian License Plate Recognition Dataset" \
        --split test \
        --output ground_truth_test.csv

Jalankan untuk tiap split (train/val/test) yang ingin dievaluasi.
"""

import argparse
import csv
import os
from pathlib import Path


def load_classes(classes_path: str):
    """Membaca classes.names -> list karakter, index = class_id."""
    with open(classes_path, "r", encoding="utf-8") as f:
        # rstrip agar tidak ikut newline, tapi tidak strip spasi jika memang
        # ada baris kosong yang tidak disengaja di akhir file
        lines = [line.rstrip("\n").rstrip("\r") for line in f]
    # buang baris kosong di akhir file (umum terjadi)
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def parse_label_file(label_path: str, classes: list):
    """
    Membaca satu file label YOLO (per karakter) dan mengembalikan teks
    plat nomor yang sudah diurutkan kiri-ke-kanan berdasarkan x_center.
    """
    detections = []  # (x_center, character)

    with open(label_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                print(f"  [WARN] Baris tidak lengkap di {label_path}:{line_num} -> {line!r}")
                continue

            class_id_str, x_center_str = parts[0], parts[1]
            try:
                class_id = int(class_id_str)
                x_center = float(x_center_str)
            except ValueError:
                print(f"  [WARN] Gagal parse di {label_path}:{line_num} -> {line!r}")
                continue

            if class_id < 0 or class_id >= len(classes):
                print(
                    f"  [WARN] class_id {class_id} di luar jangkauan classes.names "
                    f"({label_path}:{line_num})"
                )
                continue

            character = classes[class_id]
            detections.append((x_center, character))

    # urutkan kiri ke kanan
    detections.sort(key=lambda d: d[0])
    plate_text = "".join(ch for _, ch in detections)
    return plate_text


def main():
    parser = argparse.ArgumentParser(
        description="Konversi anotasi YOLO per-karakter menjadi ground_truth.csv"
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Path folder root dataset (berisi classes.names, images/, label/)",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val", "test"],
        help="Split yang ingin dikonversi",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path file CSV output (default: ground_truth_<split>.csv)",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    classes_path = dataset_dir / "classes.names"
    images_dir = dataset_dir / "images" / args.split
    labels_dir = dataset_dir / "labels" / args.split
    output_path = args.output or f"ground_truth_{args.split}.csv"

    if not classes_path.is_file():
        raise FileNotFoundError(f"classes.names tidak ditemukan di: {classes_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Folder label tidak ditemukan: {labels_dir}")

    classes = load_classes(str(classes_path))
    print(f"Jumlah kelas karakter dimuat: {len(classes)}")
    print(f"Contoh kelas: {classes[:5]} ...")

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in image_extensions
    )
    print(f"Jumlah gambar pada split '{args.split}': {len(image_files)}")

    rows = []
    missing_labels = 0
    empty_plates = 0

    for image_path in image_files:
        label_path = labels_dir / (image_path.stem + ".txt")
        if not label_path.is_file():
            missing_labels += 1
            print(f"  [SKIP] Tidak ada file label untuk: {image_path.name}")
            continue

        plate_text = parse_label_file(str(label_path), classes)
        if not plate_text:
            empty_plates += 1
            print(f"  [WARN] Plate text kosong untuk: {image_path.name}")

        rows.append({"image": image_path.name, "ground_truth": plate_text})

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "ground_truth"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSelesai. {len(rows)} baris ditulis ke: {output_path}")
    if missing_labels:
        print(f"  {missing_labels} gambar dilewati karena tidak ada file label.")
    if empty_plates:
        print(f"  {empty_plates} gambar menghasilkan teks plat kosong (cek label-nya).")


if __name__ == "__main__":
    main()
