# Stage 1: rerun 4×4, 10 seed, model terakhir

> For the consolidated current record and the final 50×50 diagnosis, use
> [`README_STAGE1_CONSOLIDATED.md`](README_STAGE1_CONSOLIDATED.md). This file
> is retained as the historical rerun protocol.

Pilot yang dikirim lewat Kaggle API: **seed 0, horizon 500, 2 juta steps**,
CPU, map seed 2026. Notebook privat dan metadata berada di
`kaggle/stage1_4x4_seed0/`; `submission.json` mencatat versi dan status saat submit,
bukan status live atau klaim training selesai. Horizon 500 dipilih untuk pilot 4×4
agar lebih banyak episode selesai dan lebih sedikit langkah setelah pembersihan.
Jika melanjutkan seri pilot ini, gunakan horizon 500 juga untuk seed 1–9.
Contoh horizon 2,000 di bawah adalah protokol baseline sebelumnya, bukan pilot ini.

Arsitektur eksplisit: actor `14 → 128 → 128 → 7` logits Categorical dan critic
`14 → 128 → 128 → 1` untuk V(s), hidden activation Tanh, parameter hidden terpisah.
Konfigurasi `net_arch=dict(pi=[128,128], vf=[128,128])` setara dengan bentuk list
sebelumnya pada SB3 yang dipakai. Tes memeriksa pemisahan parameter, dimensi output,
distribusi aksi, dan aliran gradient ke kedua jaringan.

Runner: `kaggle_stage1.py`. Jalankan **satu training seed per sesi Kaggle**,
seed 0 sampai 9. Jangan memilih hanya seed yang berhasil atau mengganti konfigurasi
di tengah seri. Jika konfigurasi berubah, mulai seri baru dan laporkan seluruh seed.

## Menjalankan di Kaggle

Install di cell terpisah (skrip tidak melakukan install saat diimpor):

```python
!pip install -q stable-baselines3==2.9.2 gymnasium==1.2.0 matplotlib
```

Upload skrip sebagai `/kaggle/working/kaggle_stage1.py`, kemudian:

```python
SEED = 0  # sesi berikutnya: 1, 2, ..., 9
!python /kaggle/working/kaggle_stage1.py --grid 4 --seed {SEED} --map-seed 2026 --horizon 2000 --timesteps 2000000 --output-root /kaggle/working/stage1
```

Jika source ditempatkan di dataset Kaggle, ganti path skripnya; output tetap di
`/kaggle/working/stage1`. Unduh folder `4x4/map2026_seed0` sebelum mengakhiri sesi.
Folder yang sudah ada tidak ditimpa. Untuk mengulang seed yang sama gunakan
`--run-name repeat_seed0`, dengan konfigurasi dan versi software yang sama.
Selalu mulai dari bobot baru; tidak ada resume, early stopping, best model,
atau checkpoint antara. `last_model.zip` disimpan setelah update PPO terakhir.
SB3 membulatkan budget ke rollout penuh: default 2,000,000 menjadi 2,000,896 transisi.

## Arti deterministik

- Gerakan berhasil 100%, efek energi/cleaning/charging tetap, tidak ada dirt baru.
  `step()` tidak mengambil bilangan acak.
- Peta awal dihasilkan sekali secara konseptual dari `map_seed=2026`, dan dibuat
  identik pada setiap reset, semua environment, serta semua training seed.
  Training seed mengubah inisialisasi jaringan, sampling aksi dan minibatch,
  bukan tingkat kesulitan peta. Default ini **mengubah distribusi reset** dibanding
  eksperimen lama yang mengacak peta setiap episode. Hasil baru adalah benchmark
  satu peta tetap; bukan bukti generalisasi ke peta lain.
- PPO tetap memakai sampling aksi saat belajar. Sampling diberi seed, CPU dipakai,
  satu thread menjadi default, dan deterministic algorithms PyTorch diaktifkan.
  Ini training reproducible, bukan algoritme PPO tanpa stochastic exploration.
- Evaluasi menggunakan `predict(..., deterministic=True)` (argmax). Satu episode
  sudah cukup untuk peta dan policy tetap; mengulangnya 100 kali tidak menambah
  bukti independen. Sepuluh seed yang diminta adalah **sepuluh training independen**.
- Kesamaan bit lintas versi PyTorch/NumPy/SB3 atau hardware tidak dijamin.
  Simpan manifest dan gunakan versi yang sama untuk semua run.

## Output minimum

| File | Isi |
|---|---|
| `learning_curve.png` | Satu grafik: total reward tiap episode + moving mean |
| `learning_curve.csv` | Transisi training, nomor episode, env index, total reward, mean reward |
| `policy_eval.csv` | Evaluasi argmax sebelum training, setiap ~50k langkah sesudah update, dan akhir: reward, sisa dirt, sukses, depletion |
| `last_model.zip` | Hanya bobot terakhir |
| `results.json` | Ringkasan hasil akhir; tidak otomatis mengklaim converge |
| `manifest.json`, `source_snapshot.py` | Konfigurasi, versi, seed dan source persis untuk reproduksi |

Total reward adalah jumlah reward **dalam satu episode**, bukan kumulatif seluruh
training. Mean adalah rata-rata 100 episode selesai terakhir dari semua worker;
di awal memakai episode yang tersedia. Episode simultan diurutkan berdasarkan
env index. Grafik memakai data training sampled PPO, bukan argmax. File evaluasi
ringkas dipertahankan untuk mendeteksi policy gagal meskipun reward terlihat datar;
tidak ada grafik tambahan atau log per aksi/per langkah.

## Mengapa collapse dan sudden drop terjadi pada log lama?

Bukti berikut berasal dari
`logs/last_report/stage1_static_discrete_deterministic/4x4/`.

1. **Reward tidak sepenuhnya sejalan dengan all-clean.** Pada `results.json`,
   best sampled mencapai 100% sukses tetapi mean reward −35.63; last sampled hanya
   34% sukses tetapi mean reward +42.49. Reward naik sambil keberhasilan turun.
   Dalam mode `progress`, tidak ada penalti per langkah untuk dirt yang dibiarkan.
   Stay di dock memberi nol, sedangkan navigasi berbiaya. Return bisa plateau pada
   kebijakan yang belum menyelesaikan pembersihan.
2. **Collapse menjadi Stay terlihat langsung.** Pada 300k langkah di
   `progress_eval.csv`, fraksi aksi training Stay = 1.0, sisa dirt evaluasi = 13,
   sukses = 0. Pada final argmax, rata-rata Stay = 1,975.43 dari 2,000 langkah,
   sukses hanya 2%. Ini bukan sekadar smoothing grafik.
3. **Drop terbesar berasal dari penalti depletion.** Dari 600k ke 650k langkah,
   mean reward evaluasi turun dari +20.50 menjadi −4,775.07 dan mean depletion
   naik dari 0.09375 menjadi 80 per episode. Penalti 80 × 60 = 4,800 menjelaskan
   sebagian besar nilai negatif itu. Setelah baterai habis, robot direlokasi ke
   dock dengan baterai nol; jika keluar sebelum charging cukup, depletion dapat
   berulang. Ini konsekuensi dinamika saat ini, bukan alasan menghapus titik drop.
4. **Drop reward tidak selalu collapse tugas.** Dari 1.40M ke 1.45M, reward turun
   +39.49 → −138.39, tetapi sukses naik 28.125% → 90.625%, tanpa depletion.
   Biaya/penalti aksi lain dan aktivitas sesudah bersih dapat menurunkan return.
   Log agregat ini tidak cukup untuk menentukan setiap aksi penyebab drop tersebut.
5. **Sampled dan argmax berbeda.** Best argmax lama hanya 28% sukses dan rata-rata
   668.26 invalid actions per episode; last argmax 2%. Kebijakan lokal tanpa memory
   dapat berulang pada aksi yang tidak membantu, sementara sampling kadang keluar
   dari pola itu. Mengganti evaluasi ke argmax bukan jaminan kualitas meningkat.

Episode tetap berjalan sampai horizon meskipun semua dirt sudah bersih. Dengan
horizon 2,000, banyak langkah setelah pembersihan masih berkontribusi ke return.
Entropy coefficient tetap .03 mendorong eksplorasi sehingga kebijakan training
tidak diharapkan menghasilkan garis reward yang benar-benar datar.

Learning rate lama konstan 3e-4, clip .2, target KL .03. Runner baru memakai
learning rate linear 1e-4 → 1e-5, clip .1, target KL .01 untuk membatasi perubahan
policy dan mengurangi drift akhir. Ini **mitigasi yang belum divalidasi dengan
10 full run**, bukan bukti kausal bahwa learning rate adalah penyebab utama.
Rumus reward, biaya Stay, horizon baseline 2,000, observasi lokal tanpa memory,
dan tidak adanya action masks tetap dipertahankan. Jangan menganggap perubahan
optimizer menyelesaikan masalah keselarasan reward dengan tujuan all-clean.

## Menilai hasil 10 seed

Gunakan budget dan konfigurasi identik. Periksa bagian akhir masing-masing kurva
(misalnya 20% terakhir), bukan puncak di tengah training. Tetapkan toleransi plateau
reward sebelum membaca hasil final; laporkan level reward, perubahan antar-window,
dan variasinya. Periksa juga argmax terakhir serta evaluasi menjelang akhir:
plateau dengan dirt tersisa bukan model yang berhasil. Jangan melabeli plateau
akibat learning rate mengecil sebagai bukti konvergensi optimal.

Laporkan seluruh 10 hasil termasuk seed gagal. Hasil boleh disebut stabil pada
10 seed hanya setelah semua run selesai dan memenuhi kriteria yang sama. Run pendek
lokal hanya menguji reproduksibilitas dan integritas runner, bukan konvergensi.

Referensi implementasi:
[SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
[PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html).
