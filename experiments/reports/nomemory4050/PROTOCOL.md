# 40x40 transfer dan tuning 50x50 tanpa memori

Parent: last model `s1-50x50-ent001-seed5-5m`, 14 fitur, final dirt 11 dan depletion 0 pada horizon 10k. Ini hasil terbaik tunggal yang ditemukan dalam output lokal 14 fitur, bukan konfigurasi robust: seed 1–5 pada batch tersebut menghasilkan 120,144,74,120,11 dirt. Checkpoint 5 dirt visited-23 dan hasil hybrid tidak termasuk baseline ini.

Tiga pilot menggunakan parent tersebut, seed 2, additional budget 2M, checkpoint/evaluasi setiap 250k, horizon 10k, replay reset 0, tanpa visited map, recurrent memory, action mask atau planner. Parent dahulu dilatih dengan replay reset 5%; itu curriculum training, bukan memori actor. State replay lama dihapus dari source pilot untuk mencegah kontaminasi grid 40.

- `chevin77/s1-40-local14-vf0p5-s2`: transfer 50 ke 40, vf_coef 0.5.
- `chevin77/s1-50-local14-vf0p5-s2`: kontrol continuation 50, vf_coef 0.5.
- `chevin77/s1-50-local14-vf0p05-s2`: hanya vf_coef berbeda dari kontrol, 0.05.

Ini bukan training 40 dari nol. Normalisasi posisi mengikuti ukuran grid. Obstacles tetap lima koordinat dari konfigurasi besar; map seed 2026 bukan jaminan peta 40 adalah crop peta 50. Initial dirt 40=1577, 50=2423. Evaluasi transfer awal 40 sebelum update menghasilkan 35 dirt. Smoke training 2048 transitions selesai dan environment ketiga pilot diverifikasi menghasilkan 14 fitur, tanpa atribut visited.

## Perbandingan konfigurasi aktual

| Parameter | Stage 2 7x7 final | Stage 1 50x50 parent 11 dirt |
|---|---|---|
| Horizon | 500 | 10,000 |
| Movement success | 0.9 | 1.0 |
| Dirt baru | event p=0.01, increment [0,0.05] | tidak ada |
| Move energy | [0.9,1.1] | 0.005 |
| Clean energy | [1.8,2.2] | 0.01 |
| Stay energy | [0.08,0.12] | 0.0005 |
| Charge gain | [4.5,5.5] | 5 |
| Learning rate | 1e-4 ke 1e-6 | 3e-6 ke 3e-7 |
| Entropy coefficient | 0.03 ke 0.003 | 0.01 konstan |
| PPO epochs | 4 | 1 |
| Clip range | 0.1 | 0.05 |
| Value coefficient | 0.5 | 0.5 |
| Training tahap ini | 10M | continuation 5M, sudah memiliki riwayat training parent |
| Replay reset saat training | tidak ada | 5%, dimatikan dalam pilot baru |
| Evaluasi | 100 episode dengan transition seeds | argmax pada satu peta statis |

Tetap sama: 14 fitur, tujuh aksi, actor/critic [128,128] Tanh, capacity/initial battery 100, gamma/GAE 0.995, 8 env, rollout 256/env, batch 256, max grad norm 0.5, target KL 0.01, reward scale 0.01, remaining reward alpha_global 20, alpha_clean 15, move cost 0.005, clean cost 0.1, charge cost 0.05, penalti charge/clean/relocation yang sama, Stay/blocked penalty 0. Energy berbeda dari reward cost. Normalisasi global oleh jumlah sel membuat penalti per unit dirt sekitar 58x lebih kecil pada 50 daripada 7.

Manifest `config` dan source dipakai sebagai acuan; beberapa nilai default dalam `arguments` ditimpa oleh config JSON. Last model tetap hasil utama; checkpoint hanya diagnosis. Tidak ada klaim generalisasi atau nol dirt dari pilot yang masih berjalan.
