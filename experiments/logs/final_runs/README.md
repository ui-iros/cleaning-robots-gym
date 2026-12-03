# Final training logs

Folder ini memisahkan hasil final terbaru dari eksperimen lama agar model dengan konfigurasi berbeda tidak tercampur.

## Hasil yang dipakai (`latest/`)

`latest/` berisi hasil final terbaru untuk presentasi dan analisis:

- `latest/static_4x4/seed_0` sampai `seed_9`: Stage 1 static 4×4, 3 juta transitions.
- `latest/static_7x7/seed_0` sampai `seed_9`: Stage 1 static 7×7, 10 juta transitions.
- `latest/dynamic_4x4/seed_0` sampai `seed_9`: Stage 2 C1 dynamic 4×4, 5 juta transitions.
- `latest/dynamic_7x7/seed_0` sampai `seed_9`: Stage 2 C1 dynamic 7×7, 10 juta transitions.

Semua run terbaru menggunakan **last model**, horizon 500, reward scale 0,01, `Stay cost = 0`, dan `blocked-move penalty = 0`. Model tidak dipilih menggunakan best checkpoint.

Setiap folder seed menyimpan `manifest.json`, `results.json`, learning curve, hasil evaluasi, source snapshot, dan `last_model.zip` jika tersedia. Konfigurasi yang benar selalu mengikuti `manifest.json` pada folder seed tersebut.

## Arsip lama (`legacy_with_stay_and_blocked_penalties/`)

Folder ini hanya disimpan sebagai riwayat eksperimen dan **bukan hasil final yang dipakai**. Run lama masih menggunakan reward shaping tambahan:

- static 4×4: `Stay cost = 0,1`, blocked-move penalty `0,5`, horizon 500;
- static 7×7: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 2.000;
- dynamic 4×4: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 500;
- dynamic 7×7: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 2.000.

Arsip ini diberi nama eksplisit karena kedua penalty tersebut kemudian dihapus agar perilaku dipelajari dari global cleaning reward dan action cost yang sudah ada.

## Mengapa reward scale 0,01 membantu

Scaling mengalikan seluruh reward training dengan konstanta positif 0,01, sehingga secara teori tidak mengubah aksi mana yang optimal. Manfaatnya adalah membuat target value, advantage, dan gradient critic lebih kecil serta lebih stabil. Sebelum scaling, akumulasi global dirt penalty menghasilkan return berukuran besar sehingga critic sulit mengikuti dan update actor dapat berubah terlalu tajam. Setelah scaling, critic lebih mudah mengestimasi return dan policy lebih stabil. Nilai evaluasi lingkungan tetap dapat dibaca pada skala aslinya.

## Mengapa horizon 500 lebih baik

Horizon yang lebih pendek membatasi akumulasi reward dan kesalahan value dalam satu episode. Model mendapat lebih banyak episode yang lengkap pada budget transitions yang sama, sehingga pola membersihkan, kembali ke dock, dan melanjutkan eksplorasi diulang lebih sering. Horizon 2.000 memberi ruang terlalu panjang bagi loop aksi atau drift kecil untuk mendominasi return; horizon 500 menurunkan variance target tanpa mengubah reward maupun arsitektur model.

## Viewer compatibility

Model berasal dari Kaggle dan metadata versi tersimpan di masing-masing manifest. Jika viewer lokal gagal memuat model, samakan versi Python, NumPy, PyTorch, Gymnasium, dan Stable-Baselines3 dengan manifest/source snapshot run tersebut.
