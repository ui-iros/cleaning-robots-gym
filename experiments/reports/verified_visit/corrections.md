# Configuration corrections

The historical ent001_multiseed and lowdrift10 launch arguments used constant entropy 0.01, despite earlier chat descriptions claiming 0.01 to 0.001. Their downloaded results remain valid for the actual constant-entropy configuration; they are not entropy-decay experiments. All share a pretrained seed-0 P5 parent, so seed changes test continuation randomness, not independent from-scratch training.

Coverage attempts failed technically. The adapter also incorrectly placed old relative-dock columns onto the new coverage position, and did not zero the new column. No modeling conclusion is justified from those failed runs.

New matched seed-1 pilots explicitly use entropy 0.01 to 0.001 and LR 3e-7 to 3e-8. Both disable replay because old replay snapshots lack visited history. Visited pilot appends nine local visit flags after all original 14 features (23 total). First-layer new columns are zero, preserving parent actor and critic outputs at initialization. Old 14-dimensional diagnostic probes are removed; live-rollout critic diagnostics remain. Last-model evaluations and diagnostic checkpoints remain enabled. These pilots isolate local visited information under the same new training conditions; comparison with old runs also changes replay.
