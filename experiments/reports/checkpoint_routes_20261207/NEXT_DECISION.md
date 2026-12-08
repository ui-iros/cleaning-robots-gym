# Diagnosis dan eksperimen berikutnya

## Diagnosis yang sudah dijalankan

Perbandingan frozen-policy pada trajectory yang sama menghasilkan:

- Checkpoint sekitar 4M: 5 dirt, 58 titik keputusan berbeda dari model last sekitar 5M.
- Model last sekitar 5M: 48 dirt.
- Pada setiap sisa dirt, `visits=0`; policy membersihkan ketika robot benar-benar berada di sel kotor (`on_dirty_nonclean=0`).
- Perbedaan aksi muncul dari margin kecil. Contoh awal: South 0.5046 versus East 0.4941 pada checkpoint, sedangkan model last membalik ranking menjadi East 0.5008 versus South 0.4979.
- Oracle/nearest-route probe memperbaiki dirt pada state yang sama, sehingga reward dan dinamika menyediakan rute yang lebih baik. Probe ini hanya diagnosis karena memakai informasi simulator.

Pada state checkpoint 4M sekitar langkah 9,000:

- Dirt awal: 5.
- Critic: −0.1982.
- Sampled Monte Carlo return 16 rollout: mean −0.0212, standard error 0.0046.
- Jadi critic lebih pesimistis sekitar 0.177 daripada return sampled pada state ini. Ini adalah bukti lokal, bukan klaim kalibrasi seluruh state.

## Keputusan eksperimen

Eksperimen berikutnya adalah **actor-frozen continuation** dari parent yang sama, dengan konfigurasi environment, reward, observation, seed, dan budget continuation tetap sama. Semua parameter actor dibekukan; hanya critic yang boleh diperbarui. Evaluasi tetap deterministic argmax, last model tetap hasil utama, dan checkpoint tetap diagnostik.

Tujuan eksperimen ini adalah isolasi kausal:

- Jika actor-frozen mempertahankan sekitar 5 dirt, late policy drift actor adalah penyebab utama.
- Jika tetap memburuk, perubahan actor bukan penjelasan tunggal; perhatian berpindah ke mismatch critic/rollout dan kualitas state distribution.

Jangan mengubah alpha, formula global, observation, penalty, horizon, atau menambah timesteps sebelum eksperimen isolasi ini selesai. Actor-frozen adalah diagnosis, bukan kandidat final untuk paper.

