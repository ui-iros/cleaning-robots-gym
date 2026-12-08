# Audit reward, scaling, observability dan critic — 50×50

Sumber utama: checkpoint diagnostik visited 4.001.792 transitions, sisa 5 dirt; 23 fitur (14 fitur awal + 9 local visited flags). Bukan konfigurasi final paper 14 fitur. Semua tes lokal; tidak mengubah paper atau meluncurkan training Kaggle baru.

## 1. Rumus dan tujuan reward

Seluruh transisi probe lolos pemeriksaan bahwa reward adalah jumlah komponen dan global penalty tepat `-20 * remaining / (3 * 2494)`. Training wrapper mengalikan total reward 0,01 sekali. Tidak ditemukan salah tanda atau kesalahan denominator pada probe ini.

Dari state langkah 9.000, 5 dirt, horizon probe 2.000 dan gamma 0,995:

| Keputusan lanjutan | Scaled discounted return | Dirt akhir |
|---|---:|---:|
| Stay terus | −0,026730 | 5 |
| Policy argmax | −0,036729 | 5 |
| Menuju dirt terdekat, Clean, lalu Stay | +0,019754 | 4 |
| Mengunjungi semua dirt dengan shortest-path oracle, lalu Stay | +0,179243 | 0 |

Rute yang membersihkan memang lebih menguntungkan dengan reward saat ini. Akan tetapi, bergerak tanpa menghasilkan cleaning lebih buruk daripada Stay karena tetap membayar movement cost. Penalty negatif bukan instruksi eksplorasi, dan optimasi discounted return bukan kendala keras zero-dirt. Oracle hanya diagnosis memakai peta simulator, bukan keberhasilan policy.

## 2. Sinyal global melemah saat grid diperbesar

Satu unit dirt memberi penalty mentah 0,002673 per langkah pada 50×50, atau 0,00002673 setelah scaling. Pada 7×7, normalisasi menggunakan 43 cleanable cells, dibanding 2.494 pada 50×50: kontribusi per unit menjadi 58 kali lebih kecil. Ini konsekuensi rumus rata-rata, bukan bug aritmetika. Menaikkan alpha juga mengubah rasio reward dan target critic, sehingga tidak bisa dianggap perbaikan otomatis.

Dengan gamma 0,995, bobot reward 500 langkah ke depan hanya 0,08157; pada 1.000 langkah menjadi 0,006654. Menambah total transitions tidak mengubah discount factor tersebut. Untuk satu dirt yang lokasinya sudah diketahui, perbandingan ideal dengan Stay masih menguntungkan sampai sekitar 371 langkah perjalanan (asumsi satu unit, lalu Stay, tanpa depletion). Kesulitan sebenarnya adalah menemukan urutan aksi yang produktif.

## 3. Scaling masih berpengaruh pada optimisasi

Uji memakai rollout yang sama, checkpoint yang sama, delapan minibatch dari 2.048 transitions, tanpa update bobot. Ketika skala reward berubah, output critic dan target juga diskalakan konsisten; actor tidak diubah.

| Reward scale | Actor gradient norm | Critic gradient norm | Mean shared clip factor |
|---|---:|---:|---:|
| 0,001 | 0,3324 | 0,4493 | 0,8840 |
| 0,01 (sekarang) | 0,3324 | 6,7652 | 0,07384 |
| 0,1 | 0,3324 | 510,3065 | 0,0009803 |

Pada rollout keadaan akhir, factor pada scale 0,01 adalah 0,51875, bukan 0,07384. Jadi masalah tidak seragam di semua state. Advantage normalization membuat gradien policy relatif sama ketika scale berubah konsisten, sedangkan value loss dan critic gradient berubah besar. Clipping gabungan mengecilkan gradien actor juga. Ini bukti bottleneck numerik pada sampel tersebut, bukan bukti bahwa scale 0,001 pasti memberi 0 dirt atau update Adam menjadi tepat sekian kali lebih besar. Adam, data berikutnya, dan perubahan policy tetap berpengaruh.

## 4. Critic belum akurat pada state sulit

Pada state 5 dirt, critic memberi −0,19823. Enam belas rollout sampled sepanjang 2.000 langkah dari state sama memberi mean return −0,02118 (standard error 0,00455); bootstrap sisa berbobot 0,0000443. Critic terlalu pesimistis pada state ini. Pengujian ini menggunakan sampled policy, bukan mencampur critic dengan argmax sebagai target yang sama.

Namun, bias nilai ini sendirian belum membuktikan pembalikan ranking advantage. Dua belas paired probes yang memaksa aksi pertama South atau West lalu mengikuti sampled policy tidak memisahkan ranking dengan jelas: mean S−W −0,00371, standard error 0,00522. Mengambil satu langkah ke arah dirt tidak cukup bila policy sesudahnya kembali ke rute lama. Ini menunjukkan kesulitan mengaitkan manfaat serangkaian aksi dengan keputusan awal.

## 5. Observasi tidak menyatakan global dirt tersisa

Menghapus lima dirt yang jauh dari robot pada simulator menghasilkan observasi yang identik, serta actor dan critic yang identik. Reward berikutnya berbeda. Policy tidak menerima reward sebagai input pada saat inference dan tidak memiliki recurrent state. Sembilan visited flags hanya merepresentasikan lingkungan lokal, bukan peta global riwayat perjalanan.

Ini membuktikan state aliasing pada pasangan state diagnostik yang dibuat, bukan bahwa kedua state muncul sama sering saat training. Fixed-map policy masih mungkin mempelajari rute yang lengkap; hasil ini tidak membuktikan modeling mustahil berhasil. Global dirt scalar dapat membantu membedakan selesai/belum, tetapi tetap tidak memberi lokasi dirt.

## Prioritas berikutnya

1. Uji numerik terkontrol dari parent yang sama: scale 0,01 vs 0,001; value-loss coefficient 0,5 vs 0,05. Scale baru harus disertai rescaling output critic saat warm start; tidak cukup mengganti reward wrapper. Catat gradien, KL, target critic dan argmax route pada checkpoint.
2. Jangan sekaligus mengubah alpha, horizon, observation, dan LR. Pertahankan evaluasi normal dari dock, battery level penuh, tanpa replay atau forced action.
3. Bila optimisasi sudah seimbang tetapi coverage tetap gagal, uji informasi global/temporal sebagai perubahan modeling yang dinyatakan eksplisit. Penambahan scalar global dirt tidak sama dengan peta tujuan dan tidak menjamin solusi.

Artefak: `reward_audit.json`, `gradient_audit.json`, `critic_mc.json`, `action_credit.json`. Batas pengujian: checkpoint dan beberapa state/rollout terpilih, bukan audit seluruh training atau jaminan kausal atas semua kegagalan historis.
