# Actor-frozen continuation — hasil valid version 3

Kernel: `chevin77/s1-50-scale0p01-vf0p05-actorfrozen-s2/3`.

- Status: COMPLETE, tanpa failure.
- Source notebook diverifikasi: payload `train.py` Kaggle memiliki hash yang sama dengan source lokal dan memuat `actor_frozen=True`.
- Optimizer output: `actor_frozen: true`; trainable parameter group hanya `critic`.
- Parent SHA256: `06bbccd55f39de00896ba003689c1328a7b1ee9f6dec2e059f79257337a0a0c7`.
- Additional transitions: 2,000,896.
- Last model remaining dirt: 5.
- Depletion pada horizon 10,000: 0.
- Trajectory: 2,418 Clean, 0 Stay, 0 Charge; 5 sel tersisa dan semuanya belum pernah diinjak.

## Interpretasi

Actor-frozen mempertahankan performa parent dari 5 dirt menjadi tetap 5 dirt selama continuation. Sebagai pembanding, continuation actor-trainable dengan konfigurasi kandidat yang sama menghasilkan 39 dirt pada seed 2. Ini adalah bukti kuat bahwa late actor drift merupakan penyebab utama degradasi continuation.

Hasil ini belum menjadikan actor-frozen sebagai solusi final: actor tidak lagi belajar selama continuation. Eksperimen berikutnya harus menguji update actor yang dibatasi atau trust-region yang lebih ketat, dengan actor-frozen sebagai kontrol positif dan parent sebagai baseline.
