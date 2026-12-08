# Diagnosis checkpoint 50×50 — 7 Desember 2026

Sumber: `visit_splitlr`, checkpoint 4.001.792 transitions dan last model 5.001.216 transitions, lanjutan parent P5. Keduanya memakai 23 fitur (14 fitur awal + 9 local visited flags), tanpa Stay/blocked penalty. Ini diagnostic branch, bukan konfigurasi final paper 14 fitur.

## Bukti trajectory yang direproduksi

| Ukuran pada 10.000 langkah | Checkpoint 4M | Last 5M |
|---|---:|---:|
| Sisa dirt | 5 | 48 |
| Sel dengan dirt tersisa | 5 | 35 |
| Sel sisa yang belum diinjak | 5 | 35 |
| Sel sisa yang belum terlihat | 0 | 2 |
| Langkah terakhir Clean yang berhasil | 8.265 | 8.076 |
| Stay / Charge | 0 / 0 | 0 / 0 |
| Menginjak dirt tetapi memilih bukan Clean | 0 | 0 |

Pada state langkah 43, posisi (15,1), checkpoint memilih South dengan peluang 0,5046 dan East 0,4941. Last model pada state yang sama memilih East 0,5008, South 0,4979. Ranking yang hampir seri berubah setelah training; perubahan kecil tersebut dapat membawa seluruh trajectory ke rute berbeda. Pada state sepanjang trajectory checkpoint, terdapat 58 perbedaan argmax antarmodel. Ini bukan 58 perbedaan pada trajectory yang selalu sama setelah percabangan.

## Uji intervensi

Dari state checkpoint langkah 9.000 (5 dirt), meneruskan argmax 2.000 langkah tetap menghasilkan 5 dirt. Mengarahkan robot dengan shortest path ke satu sel kotor selama 27 aksi, lalu kembali ke policy, menghasilkan 2 dirt. Scaled discounted return meningkat dari −0,03673 menjadi +0,06137. Pada last model langkah 8.000, intervensi 20 aksi menghasilkan 15 dirt, dibanding 48 tanpa intervensi. Maka alternatif keputusan yang lebih menguntungkan memang tersedia dengan reward sekarang.

Intervensi memakai informasi simulator dan bukan hasil policy mandiri. Satu sampled probe tidak mengukur success rate. Critic menaksir return policy sampled; nilai argmax finite-horizon bukan target critic yang persis sama.

## Kesimpulan dan batasnya

Bottleneck yang teramati adalah coverage/rute dan perubahan ranking aksi, bukan robot menolak Clean saat menginjak dirt atau memilih Stay. Melihat dirt tidak berarti policy menyimpan lokasi itu dan kembali ke sana. Riwayat local visited sudah tersedia dalam pilot ini, sehingga tidak tepat menyebut ketiadaan memori sebagai satu-satunya penyebab.

Diagnosis terdahulu menunjukkan checkpoint 5 dirt tidak membaik sampai 30.000 langkah dan mulai depletion sekitar langkah 17.582. Memperpanjang evaluasi saja tidak cukup. Ini belum membuktikan tambahan training yang terarah tidak bisa membantu.

## Empat eksperimen baru

Satu parent checkpoint 4M, seed 1, tambahan 2 juta transitions, delapan environment, horizon 10.000, checkpoint setiap 250.000. Faktorial 2×2: reset dari trajectory akhir 0% atau 10%; learning rate parameter lama 3e−7→3e−8 atau 3e−6→3e−7. Learning rate kolom visited tetap 1e−5→1e−6. Semua memakai fresh optimizer yang sama, reward dan konsumsi energi tetap. Ini fine-tuning dari checkpoint diagnostik, bukan training independen dari nol.

Replay menyimpan posisi, battery level, semua dirt, dan visited history dari langkah 5.000, 8.000, 9.000. PPO tetap memilih seluruh aksi sendiri dan mencatat aksi yang benar-benar dijalankan. Evaluasi selalu mulai dari dock dengan battery level 100, replay dimatikan, tanpa forced action. Hasil utama batch adalah last model; checkpoint dipakai untuk menelusuri drift. Tidak mengubah konfigurasi paper.

Manifest runner dan hasil preflight: `../tail_checkpoint/batch.json` dan `../tail_checkpoint/preflight.json`. Trajectory lengkap: `checkpoint4m_trajectory.csv`, `last5m_trajectory.csv`. Probes dan probabilitas: `summary.json`.
