# Hasil batch tail checkpoint

Keempat run COMPLETE dan seluruh results, learning curves, last model, source snapshot serta delapan checkpoint per run sudah ditarik ke `experiments/logs/kaggle/tail_checkpoint`. Seluruh run dimulai dari checkpoint diagnostik yang menghasilkan 5 dirt; budget tambahan aktual 2.000.896 transitions, seed 1.

| Replay keadaan akhir | LR parameter lama | Last dirt, 10k evaluasi | Dirt, 30k evaluasi | Training menit |
|---|---|---:|---:|---:|
| 0% | 3e-7 → 3e-8 | 41 | 41 | 11,25 |
| 0% | 3e-6 → 3e-7 | 58 | 58 | 10,81 |
| 10% | 3e-7 → 3e-8 | 645 | 139 | 11,38 |
| 10% | 3e-6 → 3e-7 | 29 | 29 | 9,36 |

Tidak ada checkpoint evaluasi berkala setelah update yang mengalahkan 5 dirt awal. Semua last model tanpa depletion pada horizon 10.000, tetapi mengalami depletion berulang pada evaluasi 30.000 dan tidak memilih Charge. Tidak ada Stay pada seluruh trajectory yang dilaporkan. Semua sel dengan dirt tersisa di 10.000 langkah belum diinjak (37, 47, 411, 26 sel). Hasil 645 dirt didominasi gerak East/West, tetapi masih membaik menjadi 139 jika evaluasi diperpanjang; jangan menyatakan semua trajectory sama sekali tidak membaik dengan waktu tambahan.

Interpretasi: fine-tuning ini belum mempertahankan rute checkpoint awal. Replay 10% tidak konsisten membantu: merusak rute pada LR kecil tetapi lebih baik dibanding kontrol pada LR besar. Empat run ini memakai satu continuation seed sehingga belum merupakan kesimpulan statistik. Tidak ada bukti untuk sekadar menaikkan LR atau memperpanjang training dengan konfigurasi ini.

Langkah diagnosis berikutnya yang disarankan: bandingkan rollout advantage dan critic target pada state percabangan sebelum/sesudah update pertama; audit ketidaksesuaian objective sampled PPO dengan evaluasi argmax. Replay keadaan akhir juga memulai episode baru dengan horizon penuh 10k dan battery level sisa; periksa apakah distribusi ini membuat update didominasi depletion. Belum ada dasar menyatakan satu faktor ini penyebab tunggal atau menjanjikan 0 dirt.

Tiga kontrol Stage 2 50×50 masih RUNNING saat pemeriksaan ini. Tidak ada run baru diluncurkan pada pengecekan hasil ini.
