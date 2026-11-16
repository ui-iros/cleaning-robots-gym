Learning curves dari validasi berkala selama training.
Static: SR dan final dirt. Dynamic: mean dirt dan near-clean cells.
Keduanya juga menampilkan baterai habis dan raw reward per langkah.
Reward total = mean reward episode langsung dari log; tidak dibagi horizon.
Garis oranye = checkpoint terpilih dari aturan validasi yang tersimpan.
Tidak memakai smoothing; fluktuasi ditampilkan apa adanya.
Satu training seed: belum mengukur variasi antar-training seed.
Reward discounted/progress dan average/remaining tidak dibandingkan langsung.
Regenerasi: python experiments/plot_learning_curves.py

Sumber:
logs\stage1_static_discrete_deterministic\4x4
logs\stage1_static_discrete_deterministic\7x7
logs\stage2_dynamic_stochastic_continuous\4x4
logs\stage2_dynamic_stochastic_continuous\7x7\discounted_progress_baseline_p0.05_cd0_stay0_a10_lr1e-4_h2000_10m
logs\stage2_dynamic_stochastic_continuous\7x7\average_remaining_baseline_p0.05_cd0_stay0_a10_lr1e-4_h2000_10m