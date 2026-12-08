# Validasi continuation scale 0.01 / vf_coef 0.05 — Kaggle v2

Pemeriksaan 7 Desember 2026, sekitar 14:46 WIB (Asia/Bangkok).

## Validitas

- Ketiga notebook `chevin77/s1-50-scale0p01-vf0p05-s{2,3,4}/2` berstatus COMPLETE. Source dan output ditarik menggunakan versi `/2` eksplisit, ke `experiments/logs/kaggle/scale_vf_multiseed_v2/`.
- Seed notebook dan manifest output diverifikasi 2, 3, 4. Reward scale 0.01 dan vf_coef 0.05 diverifikasi dari protocol output.
- SHA256 parent sama untuk ketiganya: `06bbccd55f39de00896ba003689c1328a7b1ee9f6dec2e059f79257337a0a0c7`.
- Masing-masing menyelesaikan 2,000,896 additional transitions dan memiliki delapan checkpoint. Ini continuation dari parent yang sama, bukan tiga training independen dari awal.
- Output lama di `scale_vf_multiseed/` tidak digunakan. Checkpoint hanya diagnosis; hasil utama tetap last model.

## Last model dan checkpoint

Evaluasi deterministic horizon 10,000; initial dirt 2,423. Parent menghasilkan 5 dirt pada evaluasi awal semua seed. Checkpoint terbaik berikut dipilih berdasarkan remaining dirt, hanya di antara delapan checkpoint continuation yang dievaluasi; parent step 0 dikecualikan.

| Seed | Last dirt | Best checkpoint dirt | Additional transitions saat best | Depletion last |
|---|---:|---:|---:|---:|
| 2 | 39 | 9 | 751,616 | 0 |
| 3 | 36 | 14 | 1,751,040 | 0 |
| 4 | 25 | 7 | 501,760 | 0 |

Rata-rata last dirt 33.33 (rentang 25–39). Semua last model lebih buruk daripada parent 5 dirt dan checkpoint terbaik masing-masing. Tidak ada evaluasi terjadwal yang mencapai 0 dirt. Seed 4 sempat 7 dirt, lalu 708 pada 1,001,472 transitions, dan berakhir 25: hasil tersebut tidak menunjukkan kedekatan ke 0 yang konsisten.

## Trajectory dan depletion

| Seed | Sel masih kotor | Belum diinjak | Belum terlihat | Last Clean step | Depletion pertama pada horizon 30k |
|---|---:|---:|---:|---:|---:|
| 2 | 31 | 31 | 3 | 9,884 | 17,616 |
| 3 | 34 | 34 | 0 | 6,158 | 17,613 |
| 4 | 21 | 21 | 1 | 8,933 | 17,602 |

Pada horizon 10k semua sisa dirt berada pada sel yang belum diinjak. Mayoritas sudah terlihat. Semua run memilih Stay 0 kali, Charge 0 kali, dan mencatat blocked move 0. Ini mendukung diagnosis coverage/routing, bukan Stay sebagai penyebab utama pada trajectory ini.

Horizon 30k tidak mengurangi dirt lebih lanjut: tetap 39, 36, 25. Semua mengalami depletion dan tetap tidak memilih Charge. Counter depletion adalah 12,385 / 12,388 / 12,399; angka ini mencatat depletion berulang per langkah, bukan ribuan siklus baterai yang berhasil diisi ulang. Tidak ada bukti learned charging dari run ini.

## Gradien dan critic

Statistik gradien berasal dari 977 update yang dicatat tiap run.

| Seed | Mean actor norm | Mean critic norm | Mean clip factor | Median clip factor | Final value loss | Final explained variance |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0.5997 | 0.1460 | 0.8028 | 0.7928 | 0.0963 | 0.9848 |
| 3 | 0.6037 | 0.1425 | 0.8003 | 0.7935 | 0.0854 | 0.9871 |
| 4 | 0.5910 | 0.1439 | 0.8091 | 0.8012 | 0.0771 | 0.9874 |

Clip factor sekitar 0.80 menunjukkan gradien masih diperkecil oleh clipping; mean critic norm lebih kecil daripada actor norm pada konfigurasi ini. Namun perbaikan keseimbangan norm tidak menjamin kualitas rute. Explained variance terakhir tinggi, tetapi rentang sepanjang checkpoint masing-masing -1.9482–0.9848, -0.0881–0.9871, dan -0.3087–0.9874. Statistik critic training ini bukan uji kalibrasi Monte Carlo pada seluruh state sulit; tidak cukup untuk menyatakan masalah critic telah selesai.

## Keputusan

Kandidat **belum robust** untuk mempertahankan kualitas parent dan belum mencapai target 0 dirt tanpa depletion. Jangan menambah timesteps untuk kandidat ini berdasarkan hasil sekarang. Coverage dan drift kualitas policy selama continuation masih muncul pada semua seed. Pertahankan baseline reward scale 0.01; hasil ini tidak membuktikan vf_coef 0.05 sebagai solusi final atau membandingkannya secara multi-seed terhadap vf_coef 0.5. Belum ada dasar memulai benchmark algoritma lain. Tidak ada perubahan alpha, formula global, observation, atau penalti.

## Status kontrol Stage 2

Pada pemeriksaan API sesi ini, `moochy/s2-50x50-h20k-s0`, `moochy/s2-50x50-nodyn-s0`, dan `moochy/s2-50x50-detmove-s0` semuanya RUNNING. Belum ada kesimpulan hasil akhir. Kontrol h20k mengubah horizon dan budget sekaligus, sehingga bukan uji horizon murni.

Data lengkap: `results_summary.json`. Reproduksi ringkasan lokal: `.kaggle-venv/Scripts/python.exe experiments/reports/analyze_scale_vf_multiseed_v2.py`.
