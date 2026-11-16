# Archive manifest - 2026-11-15

Nothing was deleted. Original directory trees and model files were moved intact.

| Original location under experiments/logs | Archived directory | Reason |
|---|---|---|
| main | legacy_config_runs | Earlier configuration experiments; excluded from the corrected stage-1 benchmark |
| kaggle | pre_fix_kaggle_evaluation_and_config_issues | Pre-fix reward/observation configuration, changing validation seeds, incorrect training counters, argmax-only evaluation |

The former kaggle tree includes baseline_paper, tuned, an initial 100k run,
and exp/kaggle_memory. Memory had TTL=100 and different discounted rewards and
gradient clipping, so it was not a controlled memory-only ablation. Memory's
best-checkpoint selection could favor easier initial dirt maps without cleaning.

The old 4x4 final evaluation was 84%/86%, not 100%. Some small validation batches
were perfect, which is not equivalent to a perfect independent final test.
Do not relabel those old runs as 100%.

Absolute /kaggle/working paths inside original JSON are retained as historical
metadata; use the archived local files for inspection.
