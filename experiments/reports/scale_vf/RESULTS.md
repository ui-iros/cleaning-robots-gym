# Hasil scaling × value loss

Keempat run COMPLETE. Model, source, metrics dan delapan checkpoint per run telah ditarik ke `experiments/logs/kaggle/scale_vf`. Parent diagnostik sama: 5 dirt pada eval awal; seed 1; tambahan aktual 2.000.896 transitions.

| Scale | vf_coef | Last dirt 10k | Dirt 30k | Depletion 30k | Mean clip factor seluruh update |
|---|---|---:|---:|---:|---:|
| 0,01 | 0,5 | 41 | 41 | 12.383 | 0,461 |
| 0,01 | 0,05 | 29 | 26 | 0 | 0,800 |
| 0,001 | 0,5 | 107 | 107 | 12.317 | 0,822 |
| 0,001 | 0,05 | 542 | 263 | 12.161 | 0,829 |

Semua evaluasi standar 10k tanpa depletion dan tanpa Stay/Charge. Sel sisa seluruhnya belum diinjak. Model 542 dirt didominasi East/West (3.685/3.659 aksi). Pada evaluasi 30k, kandidat scale 0,01/vf 0,05 memilih Stay 14.118 kali, tidak Charge, dan masih menyisakan 26 dirt. Nol depletion bukan bukti keberhasilan charging.

Kontrol mengulang tepat hasil 41 dirt dan trajectory sebelumnya. vf 0,05 pada scale 0,01 sempat 7 dirt di 1.251.328 transitions, lalu last model memburuk menjadi 29. Tidak ada evaluasi checkpoint setelah update yang mengalahkan 5 dirt awal pada batch ini. Jangan menyajikan 7 dirt sebagai hasil final atau bukti convergence.

Mean critic gradient turun dari 1,413 pada kontrol menjadi 0,142 / 0,107 / 0,0109 pada tiga varian. Mean actor gradient relatif serupa (0,591–0,604). Dengan demikian dominasi critic dan clipping memang berkurang, tetapi kualitas rute tidak membaik secara konsisten. Hasil satu continuation seed tidak mendukung klaim statistik atau membuktikan bahwa scaling tidak pernah bermanfaat; hasil ini menunjukkan scaling saja bukan solusi cukup bagi branch saat ini.

Kesimpulan: pertahankan scale 0,01 sebagai acuan. vf 0,05 kandidat diagnostik lebih baik daripada kontrol pada run ini, tetapi belum lebih baik dari parent. Jangan memperbesar budget atau terus mengubah skala tanpa hipotesis baru. Audit selanjutnya perlu menghubungkan perubahan ranking aksi/advantage dengan rute dan state aliasing; keberhasilan gradien bukan keberhasilan coverage. Tiga kontrol Stage 2 masih RUNNING saat pemeriksaan. Tidak ada training baru diluncurkan.

Data terstruktur: `results_summary.json`. Nilai clip di tabel adalah mean selama seluruh 977 update (mean minibatch per update), berbeda dari pengukuran rollout pertama pada audit sebelumnya.
