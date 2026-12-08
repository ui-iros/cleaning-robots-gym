# Debug coverage 50x50: perubahan yang mencapai nol dirt

## Protokol

Map 2026, static, battery awal 100, horizon 10,000. Tiga model diagnostik 23 fitur: parent, last KL=0 seed 2, dan last KL=1 seed 2. Tidak mengubah reward, biaya, atau dinamika. Hasil ini development 50x50, bukan hasil PPO 14 fitur untuk paper.

Controller hybrid menyimpan status sel dari sembilan fitur observasi lokal dan posisi dari observasi. Selama 8,000 langkah pertama aksi berasal dari PPO. Setelah itu, BFS pada sel traversable yang telah teramati mencari dirt yang pernah terlihat; bila tidak ada target dirt, mencari batas area yang belum teramati. Clean dipilih saat observasi sel saat ini menunjukkan dirt. Tidak mengambil target atau rute dari global dirt simulator. Simulator dipakai untuk metrik evaluasi saja. Switching step 8,000 adalah pilihan diagnosis, bukan parameter yang telah diuji generalisasinya.

## Perbandingan

| Model | PPO baseline final dirt | Prioritas dirt lokal saja | Memori + routing: first zero |
|---|---:|---:|---:|
| Parent | 5 | 17 | 8,146 |
| Last KL=0 | 39 | 96 | 8,265 |
| Last KL=1 | 25 | 120 | 8,131 |

Prioritas lokal saja tidak cukup: intervensi mengubah jalur coverage dan meningkatkan dirt akhir pada ketiga model. Memori + routing menyelesaikan target tertunda yang tidak dikunjungi PPO. Seluruh first-zero terjadi tanpa depletion; pengujian tambahan menjalankan episode penuh sampai 10k (lihat `memory_results.json`).

## Batas kesimpulan dan keputusan

Ini solusi hybrid, bukan learned PPO-only, bukan generalisasi multi-map, dan bukan bukti learned charging. Tiga model memakai peta deterministik yang sama; jangan menyebutnya tiga seed lingkungan independen. Kebijakan tetap tidak memilih Charge. Untuk target demo static 50x50 dalam waktu terbatas, controller hybrid merupakan jalur yang sudah menunjukkan nol dirt. Jika persyaratannya PPO murni dengan observasi sekarang, belum ada solusi tervalidasi menuju nol; hasil ini hanya memberikan target perilaku untuk riset memory/planning atau distillation berikutnya.

Reproduksi: `.venv/Scripts/python.exe experiments/debug_zero_dirt.py --memory`. Data baseline/lokal: `results.json`. Data horizon penuh hybrid: `memory_results.json`.
