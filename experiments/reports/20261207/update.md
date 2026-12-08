Update eksperimen — 7 Desember 2026
Kesimpulan: konfigurasi final 4×4/7×7 tetap menjadi acuan. Stage 1 mencapai 0 dirt pada 10/10 seed untuk kedua grid. Stage 2 menjaga rata-rata sel hampir bersih sekitar 97,97% (4×4) dan 95,86% (7×7), tanpa depletion pada 1.000 episode evaluasi per grid. Angka tersebut adalah rata-rata selama episode, bukan success rate.
1. Status 50×50 dan benchmark
Target 0 dirt tanpa depletion belum tercapai secara konsisten. Pada results.json last model yang terverifikasi, kandidat entropy 0,01 seed 5 menyisakan 11 dirt pada evaluasi standar; seed 1–4 dari kelompok sama menyisakan 120, 144, 74, dan 120. Semua merupakan lanjutan dari parent yang sama, sehingga bukan lima training independen dari nol. Benchmark antaralgoritma tetap direncanakan setelah konfigurasi 50×50 memadai.
Hasil di bawah merupakan tambahan atas arsip 5 Desember. Angka adalah sisa dirt last model pada evaluasi standar 10.000 langkah, kecuali diberi keterangan lain. Parent model, fitur, replay dan konsumsi energi berbeda antarkelompok; tabel ini mencatat eksperimen, bukan peringkat perbandingan yang seluruhnya setara. Hampir semua pilot berikut menambahkan sekitar 5 juta transitions.
2. Ringkasan eksperimen lanjutan
| Eksperimen | Sisa dirt | Temuan |
| Entropy 0,01, lanjutan seed 1–5 | 120 / 144 / 74 / 120 / 11 | Bervariasi besar antar-seed; parent sama. |
| Low-drift, 10 continuation seeds | 26–93 | Tidak ada yang mencapai 0; entropy konstan 0,01. |
| Fast batch: entropy / LR / gamma / GAE / rollout | 13–139 | Terbaik kelompok: entropy 0,01 → 13. |
| Bottleneck: entropy / LR / gamma / rollout | 25–135 | Tambahan training dapat memperburuk rute. |
| Curriculum targeted 0% / 5% / 15% | 69 / 40 / 53 | Porsi lebih besar tidak otomatis lebih baik. |
| P5 lanjutan: control / coverage / return | 55 / 25 / 29 | Perbaikan parsial, belum coverage penuh. |
| Branch-point / control | 112 / 55 | Latihan titik percabangan belum membantu. |
| Six-branch / control | 13 / 27 | Membaik pada pilot ini, belum 0. |
| Split LR: control / split / split-route | 55 / 27 / 33 | Update terpisah belum menyelesaikan rute. |
| Visited terverifikasi / baseline | 82 / 43 | Tambahan 9 fitur lokal visited belum unggul. |
| Visited + low battery / split LR | 60 / 48 | Checkpoint sempat 5 dirt; bukan last model. |
| Charging curriculum 80%: slow / faster | 35 / 26 | Charge tetap sangat jarang dipilih. |
| Critic LR × entropy: base-decay / base-high / fast-decay / fast-high | 31 / 67 / 18 / 458 | 18 terbaik kelompok; extended eval tetap 18 dan depletion. |
| Gradient clipping: shared / separate | 18 / 94 | Memisahkan clipping belum meningkatkan hasil. |
| Actor LR 10x / 5x; reset actor | 80 / 338 / 2.423 | Jadwal LR aktual meningkat; reset gagal membersihkan. |
| Forced Charge 10% | 33 (berbantuan) | Dikeluarkan dari bukti policy mandiri. |
3. Hasil debug yang paling penting
Coverage dan charging masih menjadi dua hambatan. Pada kandidat 18 dirt, 14 sel dengan sisa dirt belum pernah diinjak; evaluasi sampai 30.000 langkah tetap menyisakan 18 dirt dan kemudian mengalami depletion. Artinya, menambah waktu evaluasi saja tidak memperbaiki rute tersebut.
Policy sangat jarang mencoba Charge ketika berada di dock dengan battery level rendah. Pada salah satu training, hanya 822 dari sekitar 3,08 juta langkah di kondisi tersebut memilih Charge. Banyak pengalaman training akhirnya mengulang keluar dock dan depletion, sehingga menambah transitions belum tentu memberi pengalaman yang membantu.
Gradien critic jauh lebih besar daripada actor pada batch charging. Clipping gabungan ikut mengecilkan update actor. Namun, memisahkan clipping menghasilkan 94 dirt dibanding 18 pada pembanding: ketimpangan gradien memang terukur, tetapi perbaikan numerik ini saja belum menyelesaikan perilaku.
4. Koreksi interpretasi eksperimen
Label actor10x dan actor5x tidak sama dengan jadwal yang benar-benar dijalankan. Kode menaikkan learning rate dari 3×10⁻⁷ ke 3×10⁻⁶ / 1,5×10⁻⁶, bukan jadwal decay yang sebelumnya dimaksudkan. Hasilnya tetap dicatat, tetapi bukan bukti untuk konfigurasi yang salah dilabelkan.
Pilot charge-explore10 selesai: 5.001.216 transitions, training 26,35 menit, tercatat 33 dirt dan tanpa depletion pada evaluasi bawaan. Namun environment mengganti aksi menjadi Charge secara paksa dengan peluang 10% ketika di dock dan battery level rendah; mekanisme ini juga aktif saat evaluasi. Selain itu, PPO masih menyimpan aksi awal beserta log-probability-nya. Karena aksi dan reward tidak cocok, hasil ini tidak dipakai sebagai bukti policy charging mandiri.
Eksperimen coverage-observation awal mengalami kegagalan teknis dan kesalahan pemetaan fitur lama ke input baru; hasilnya tidak membuktikan bahwa tambahan informasi tidak berguna. Uji visited yang sudah diperbaiki menghasilkan 82 dirt dibanding baseline 43 pada kondisi yang sama. Entropy pada kelompok ent001_multiseed dan lowdrift10 sebenarnya konstan 0,01, bukan decay.
5. Stage 2 50×50 di Kaggle
Saat pemeriksaan 7 Desember, tiga run masih RUNNING: h20k (horizon 20.000 dan budget 20 juta), nodyn (dirt growth dimatikan, horizon 10.000 dan budget 10 juta), serta detmove (movement success 1, horizon 10.000 dan budget 10 juta). Ketiganya seed 0. h20k mengubah horizon sekaligus budget, sehingga hasilnya nanti tidak dapat diatribusikan hanya pada horizon.
Baseline dynamic sebelumnya mencatat final dirt sekitar 1.123,86 dan rata-rata sel hampir bersih 64,77% pada evaluasi validasi. Dirt spawn probability 50×50 adalah sekitar 0,0001724 per sel per langkah; ini bukan nilai 0,01 pada 7×7. Tiga kontrol masih memakai implementasi Stage 2 lama, sehingga klaim percepatan environment dan penyimpanan checkpoint dari batch lain tidak otomatis berlaku.
6. Uji discharge 7×7 dan langkah berikutnya
Kesimpulan discharge tetap: multiplier ×2 saat battery level ≤20% merupakan kandidat pilot yang berhasil full clean pada static dan mempertahankan rata-rata sel hampir bersih sekitar 95,84% pada dynamic. Ini terpisah dari konfigurasi utama dan belum validasi 10 seed. Detail tersedia pada section discharge di arsip berikut.
Prioritas berikutnya: perbaiki ketidaksesuaian aksi pada pilot charging dan jadwal learning rate sebelum mengulang uji terkontrol; evaluasi policy dengan bantuan environment dimatikan. Setelah itu, bandingkan coverage dan charging dari parent serta horizon yang sama. Tunggu tiga kontrol Stage 2 untuk membedakan pengaruh dirt growth, movement stochasticity dan tambahan waktu. Jangan menyimpulkan bahwa arsitektur sudah mentok atau memilih checkpoint terbaik sebagai hasil utama.
7. Ruang lingkup revisi paper
Paper diperbarui pada konfigurasi environment/initial state, global remaining-dirt penalty, reward scale 0,01, 14 fitur, actor–critic Tanh, PPO dan protokol last-model evaluation. Rencana benchmark tetap dipertahankan. Hasil benchmark historis bukan hasil konfigurasi baru; penyelesaiannya menunggu eksperimen 50×50. Revisi baru disimpan tanpa staging.
Sumber terbaru: https://www.kaggle.com/code/moochy/s1-50-charge-explore10-s1-5m
Kontrol Stage 2: https://www.kaggle.com/code/moochy/s2-50x50-h20k-s0 ; https://www.kaggle.com/code/moochy/s2-50x50-nodyn-s0 ; https://www.kaggle.com/code/moochy/s2-50x50-detmove-s0
Arsip hasil sampai 5 Desember 2026

