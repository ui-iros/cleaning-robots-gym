# Analisis Stage 1 static 7x7 — 10 training seed

Semua run memakai fixed map 2026, horizon 2.000, budget 10 juta transition,
`alpha_global=20`, Stay cost 1, entropy 0.03→0.003, dan learning rate
1e-4→1e-6. Model yang dianalisis adalah `last_model`; tidak ada checkpoint
selection. Seed 0–4 dijalankan di akun `chevin77` dan seed 5–9 di akun `moochy`.

## Ringkasan

- Final deterministic argmax: **9/10 seed sukses**.
- Sampled 100 episode: **10/10 seed memperoleh 100% SR**.
- Seluruh final argmax memiliki zero depletion; seed 9 menyisakan satu dirt.
- Sembilan seed memiliki suffix evaluasi argmax sukses sampai model terakhir.
- Enam seed mempertahankan minimal sepuluh evaluasi argmax sukses terakhir.
- Mean sampled depletion adalah 0,121 per episode; rata-rata depletion-free
  success rate adalah 88,5%.
- Mean reward 100 episode training terakhir lintas seed adalah -297,12 dengan
  standar deviasi antarseed 53,87.

| Seed | Final argmax SR | Sampled SR | Stable argmax mulai | Eval sukses beruntun | Last-100 mean ± std |
|---:|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 8,151,040 | 38 | -324.3 ± 95.4 |
| 1 | 100% | 100% | 9,601,024 | 9 | -283.3 ± 62.4 |
| 2 | 100% | 100% | 8,900,608 | 23 | -341.8 ± 80.8 |
| 3 | 100% | 100% | 6,901,760 | 63 | -263.9 ± 54.9 |
| 4 | 100% | 100% | 9,750,528 | 6 | -253.5 ± 67.5 |
| 5 | 100% | 100% | 7,350,272 | 54 | -240.8 ± 48.1 |
| 6 | 100% | 100% | 8,601,600 | 29 | -378.3 ± 95.0 |
| 7 | 100% | 100% | 9,750,528 | 6 | -254.3 ± 48.2 |
| 8 | 100% | 100% | 8,601,600 | 29 | -241.9 ± 61.6 |
| 9 | **0% (1 dirt)** | 100% | — | 0 | -389.0 ± 126.9 |

## Seed 9

Seed 9 bukan collapse menjadi Stay atau invalid-action loop. Final argmax
membersihkan 35 dari 36 dirt, memiliki zero invalid action dan zero depletion,
tetapi patrol deterministik melewatkan satu cell. Policy sempat sukses pada
beberapa evaluasi sekitar 8,35M, 8,60M, dan 9,00–9,15M transition, lalu update
berikutnya menggeser route argmax. Dari 9,20M sampai final, argmax kembali gagal.

Sampled policy seed 9 tetap sukses 100/100 karena action sampling dapat keluar
dari patrol route yang deterministik. Karena requirement memakai model terakhir,
hasil strict deterministic belum boleh disebut 10/10 converged.

## Kesimpulan

Konfigurasi sangat kuat untuk sampled policy dan menghasilkan final argmax sukses
pada sembilan seed. Namun klaim yang aman adalah **9/10 last deterministic** dan
**10/10 last sampled**, bukan 10/10 deterministic convergence. Seed 1, 4, dan 7
juga baru memperoleh suffix sukses pendek, sehingga masih sensitif terhadap late
policy drift.
