# Analisis Stage 1 static 4x4 — 10 training seed

Konfigurasi final dijalankan dari bobot baru untuk seed 0–9, fixed map 2026,
horizon 500, dan 3 juta transition. Semua angka model berasal dari `last_model`;
tidak ada checkpoint selection. Source hash dan identitas seed pada manifest setiap
run telah diverifikasi. Untuk seed 5–9, nama folder Kaggle sama-sama mengandung
`seed5`, sehingga identitas diambil dari `manifest.arguments.seed` pada kernel
version 1–5.

## Hasil utama

- Final deterministic argmax: **10/10 seed sukses**, final dirt 0 dan depletion 0.
- Sepuluh evaluasi argmax terakhir juga sukses pada seluruh seed.
- Suffix sukses stabil dimulai antara 1,351,680 dan 2,451,456 transition.
- Sampled 100 episode: rata-rata SR **94.6%**, standar deviasi 6.53 percentage
  points, rentang 84–100%.
- Hanya 5/10 seed yang mencapai sampled SR 100%.
- Mean reward 100 episode training terakhir lintas seed: -39.76 dengan standar
  deviasi antarseed 26.55.

| Seed | Argmax SR | Sampled SR | Stable argmax mulai | Eval sukses beruntun | Last-100 mean ± std |
|---:|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 1,452,032 | 32 | -3.19 ± 4.35 |
| 1 | 100% | 100% | 1,701,888 | 27 | -27.39 ± 22.75 |
| 2 | 100% | 100% | 1,650,688 | 28 | -26.23 ± 10.92 |
| 3 | 100% | 85% | 1,751,040 | 26 | -56.55 ± 58.19 |
| 4 | 100% | 95% | 1,900,544 | 23 | -60.42 ± 42.70 |
| 5 | 100% | 100% | 1,550,336 | 30 | -9.18 ± 5.64 |
| 6 | 100% | 100% | 1,351,680 | 34 | -11.48 ± 6.34 |
| 7 | 100% | 96% | 2,250,752 | 16 | -69.58 ± 41.98 |
| 8 | 100% | 86% | 1,751,040 | 26 | -49.75 ± 60.42 |
| 9 | 100% | 84% | 2,451,456 | 12 | -83.85 ± 49.53 |

## Interpretasi

Untuk kriteria deployment deterministic (`predict(..., deterministic=True)`),
hasil memenuhi target: semua model terakhir berhasil dan tidak ada late argmax
collapse. Seed 9 adalah yang paling lambat mencapai suffix sukses stabil, tetapi
masih mempertahankan 12 evaluasi sukses berturut-turut sampai update terakhir.

Kurva training seluruh seed bergerak menuju reward yang jauh lebih baik, tetapi
level dan variance akhir belum seragam. Seed 0, 2, 5, dan 6 paling rapat; seed 3,
4, 7, 8, dan 9 masih menunjukkan sampled-training variance lebih tinggi. Karena
entropy akhir tetap 0.0003 dan training memakai action sampling, moving mean tidak
harus sama dengan return argmax.

Kegagalan sampled terutama menyisakan sekitar satu unit dirt kemudian melakukan
banyak Stay. Pada seed 3 dan 8 tidak ada depletion pada episode gagal. Seed 9
memiliki depletion pada 11 dari 16 episode gagal, tetapi depletion bukan penyebab
universal: banyak episode seed 4 dan 7 tetap sukses walaupun sempat depletion.

Kesimpulan yang aman adalah **10/10 last deterministic policy berhasil pada fixed
map**, bukan “10/10 sampled policy 100%” dan bukan generalisasi ke map lain.
