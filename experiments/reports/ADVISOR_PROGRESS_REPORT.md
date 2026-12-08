# Progress report for advisor: 50×50 and 7×7 follow-up

## Short report to send

Pak, untuk 50×50 static, eksperimen awal dengan horizon 10.000 dan 10 juta
timesteps masih menyisakan 1.723 dari 2.423 unit dirt. Setelah tuning horizon
dan entropy, capaian terbaik sebelumnya menyisakan 39 dirt (98,4% berhasil
dibersihkan) tanpa depletion. Audit lanjutan dengan konfigurasi PPO yang lebih
stabil menghasilkan satu run terbaik dengan 15 dirt tersisa, tetapi hasil
robustness lima seed berada pada 30–186 dirt (rata-rata 112,2), jadi belum bisa
disebut konvergen atau robust.

Analisis trajectory menunjukkan bottleneck utamanya bukan kehabisan baterai.
Policy berhenti melakukan cleaning sekitar langkah 8–9 ribu, tidak melakukan
Charge, dan meninggalkan sel yang belum pernah dikunjungi. Dengan observasi lokal
14 fitur tanpa memory, robot tidak memiliki informasi yang cukup untuk melakukan
coverage sistematis pada arena 50×50. Memperpanjang horizon hanya membuat policy
stall/Stay; tidak menghasilkan zero dirt.

Saya juga mencoba memindahkan konfigurasi tersebut ke 7×7. Hasil transfer itu
tidak valid sebagai benchmark karena battery semantics berubah: parent 50×50
dilatih dengan biaya energi sangat kecil, sedangkan 7×7 memakai biaya benchmark
(move=1, clean=2, stay=0,1, charge=5). Akibatnya Stage 1 berulang kali depletion
tanpa Charge, sedangkan Stage 2 collapse ke aksi Charge. Jadi hasil tersebut
menunjukkan mismatch transfer, bukan kegagalan definitif task 7×7.

Untuk laporan paper, saya menyimpulkan bahwa 50×50 sudah cukup dieksplorasi untuk
konfigurasi local-observation PPO saat ini dan sebaiknya diposisikan sebagai
scalability/partial-observability stress test. Benchmark utama tetap 7×7,
dengan training from scratch dan konfigurasi battery 7×7 yang dikunci sebelum
perbandingan algoritma.

Checkpoint sekarang sudah disimpan pada interval training. `last_model` tetap
dipakai sebagai model utama untuk audit, sedangkan checkpoint interval dipakai
untuk memeriksa kapan policy mulai stall atau collapse.

## Technical record

### Best controlled 50×50 configuration

| Parameter | Value |
|---|---|
| Map | 50×50, fixed `map_seed=2026` |
| Observation | 14 local features, no memory/recurrent state/action mask |
| Horizon | 10,000 |
| PPO rollout | 1,024 steps, 1 epoch, 8 environments |
| Entropy | `.005` fixed |
| Learning rate | `3e-6 → 3e-7` |
| `gamma`, GAE | `.995`, `.995` |
| Clip range | `.05` |
| Reward | remaining-dirt, `alpha_global=40`, scale `.01` |
| Training budget | 2,000,000 requested; 2,007,040 collected |
| Primary checkpoint | `last_model` |

Best single run: seed 2, 15 dirt remaining at 10,000 steps. The five-seed
robustness sweep produced final dirt `[152, 41, 152, 30, 186]`, mean 112.2,
with zero Charge actions and zero battery depletions in every standard trace.

### Additional checks

- Extending the best seed-2 rollout to 20k/30k steps reached 7 dirt but then
  stalled; it did not reach zero.
- A central-dock ablation (`dock=(25,25)`) reached 319 dirt remaining. Because
  the parent policy was trained with a corner dock, this is a transfer ablation,
  not a clean causal estimate of dock geometry.
- The 7×7 transfer batch (five static and four dynamic runs) completed but is
  excluded from benchmark claims. Static runs ended at 5 dirt with repeated
  depletion and no Charge; dynamic runs had mean final dirt 46.40 and selected
  Charge for essentially all deterministic evaluation actions.

## Interpretation for the paper

The defensible claim is not that the environment is impossible at 50×50. The
defensible claim is that a local, memoryless PPO policy that is effective on
small maps does not scale reliably to 50×50 under delayed coverage credit. A
larger-grid solution would need persistent coverage information, frontier
features, a curriculum, hierarchical navigation, or planner assistance.

The formal benchmark should therefore remain 7×7. For that benchmark, each
algorithm must be trained from scratch under one locked task contract and
evaluated with zero-dirt success, final dirt, never-visited coverage, time to
clean, and battery depletions. Successful and failed seeds must both be
reported.

## Evidence locations

- Consolidated Stage 1 record: [`README_STAGE1_CONSOLIDATED.md`](../README_STAGE1_CONSOLIDATED.md)
- 7×7/50×50 transfer results: [`7x7_best50_transfer/results_summary.md`](7x7_best50_transfer/results_summary.md)
- Central-dock manifest: [`stage1_center_dock/manifest.json`](stage1_center_dock/manifest.json)
- Robustness launch manifest: [`stage1_robustness/batch.json`](../stage1_robustness/batch.json)
