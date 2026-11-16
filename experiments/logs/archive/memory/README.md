# Memory experiments only

The 4x4 and 7x7 200/200 results under stage1_static_discrete_deterministic use
78/210 observation features, persistent map memory, action masks and sampled PPO.
They are NOT evidence of 100% success with the paper's local 14-feature observation.
The matching runnable script is experiments/kaggle_100_memory.py.

Moved here without changing checkpoints, manifests, source snapshots or evaluation
results. Historical paths inside those files describe their original location.
See experiments/README_stage1.md for the full memory result and argmax failures.
