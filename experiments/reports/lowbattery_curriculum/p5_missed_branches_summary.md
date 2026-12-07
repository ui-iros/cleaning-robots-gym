# Diagnosis rute P5 — 6 Desember 2026

Model: last_model P5, 50x50 static, map seed 2026, battery multiplier 1. Tidak ada training baru atau perubahan reward. Diagnosis memakai environment snapshot asli, reward scale 0.01 dan gamma 0.995.

Metode: replay rute, ambil pertemuan terdekat paling awal dengan setiap sel dirt yang tersisa, hanya ketika sel tempat robot berdiri sudah bersih. Dari state identik, coba masing-masing tujuh aksi lalu lanjutkan policy argmax selama total 2.000 langkah. Uji tambahan memaksa rute pendek ke target dan Clean lalu kembali ke policy. Rute paksa menggunakan peta lengkap hanya untuk diagnosis, bukan hasil keberhasilan PPO. Nilai bootstrap r+gamma*V merupakan perkiraan critic, bukan Q yang benar.

## Temuan

- Delapan dari sepuluh sel tersisa pernah berjarak satu langkah dari robot pada state yang diperiksa; dirt tetangga masuk local observation. Dua sel lainnya berjarak minimum Manhattan dua. Seluruh sepuluh target tetap tidak diinjak oleh rute baseline.
- Keputusan melewatkan dirt muncul saat baterai masih sekitar 70–100%. Stay saat baterai rendah merupakan masalah lanjutan, bukan penyebab tunggal.
- Target (16,22), langkah 3329, baterai 74.275%: actor memilih W (sekitar 96%), peluang E menuju target hanya 2.50%. Return scaled 2.000 langkah naik dari 0.27436 menjadi 0.64191 jika aksi pertama E lalu policy. Sisa dirt pada akhir continuation turun 87 menjadi 83. Bootstrap critic justru memberi W -0.17516 dan E -0.25091.
- Target (15,22): peluang E hanya 0.0104%, meskipun return continuation E 0.38586 lebih tinggi dari arah pilihan S 0.34993. Bootstrap juga lebih menyukai S. Ini menunjukkan alternatif menguntungkan sangat jarang tersampling pada state tersebut.
- Tiga dari sepuluh aksi pertama menuju target menghasilkan return continuation lebih tinggi; ketiganya dinilai lebih rendah oleh bootstrap critic. Ini bukan bukti critic global rusak: critic mempelajari policy sampled, sedangkan continuation uji ini argmax, dan beberapa state alternatif jarang ditemui.
- Tidak semua detour menguntungkan untuk objective discounted. Target (1,4): detour menghasilkan dirt akhir 55 dibanding 69, tetapi return 2.18005 dibanding 2.22761. Sebaliknya target (15,23) menaikkan return -0.49163 menjadi -0.24593, tetapi dirt akhir memburuk 362 menjadi 563. Urutan reward dan perubahan rute berikutnya berpengaruh; return dan dirt akhir tidak identik.

## Implikasi dan eksperimen berikut

Jangan langsung menambah budget training atau menganggap semua masalah berasal dari Stay. Prioritaskan uji reset curriculum pada state tepat sebelum percabangan ketika current cell sudah bersih, bukan hanya posisi dekat dirt. Pertahankan reward/modeling dan bandingkan dengan kontrol dari parent P5 yang sama. Evaluasi apakah peluang aksi menuju target dan last-model dirt membaik sekaligus tanpa merusak rute awal. Sebelum perubahan critic lanjutan, estimasi sampled continuation pada state kritis untuk membandingkan target yang sejalan dengan policy training.

Jika alternatif yang memberi dirt lebih rendah tetap kurang menguntungkan pada objective, uji gamma secara terpisah dengan kontrol yang sama; perubahan gamma bukan jaminan 0 dirt dan dapat menambah kesulitan value learning. Jangan gabungkan dengan perubahan reward/entropy agar hasil dapat diatribusikan.

Detail seluruh cabang: `p5_missed_branches.json`. Script reproduksi: `experiments/debug_p5_missed_branches.py`. Hasil ini satu model, satu fixed map, sepuluh state terpilih, bukan klaim generalisasi.
