# Bottleneck 50x50: checkpoint trajectory audit

Same-state comparison uses 16,000 observations on the original P5 trajectory, with the original source snapshot and no replay during evaluation. Checkpoints are diagnostic only; new experiments all start from the P5 last model, not the selected 0.5M checkpoint.

| Model | Changed argmax decisions on parent states | Dirt 10k | Dirt 20k/30k |
|---|---:|---:|---:|
| P5 | 0 | 26 | 11 |
| Branch +0.5M | 54 | 17 | 10 |
| Branch +1M | 73 | 34 | 19 |
| Branch +5M | 168 | 112 | 98 |

At +1M and +5M, first trajectory divergence is step 1167 at (16,46), battery 90.58%, changing N to E. Therefore low battery and Stay cannot explain the initial route degradation. Only 1.05% of the audited parent states change argmax at +5M, but those decisions can change the subsequent trajectory substantially. This is evidence of route sensitivity and policy drift, not proof every changed action is wrong.

All final checkpoint traces have no depletion or Charge; Stay dominates late. Extending evaluation 20k to 30k produces no improvement. Failure has an early coverage component and a late inactivity component.

Critic diagnostics on the final sampled batch show explained variance 0.030 and tanh saturation 1.9%; earlier explained variance fluctuates widely. These batch-specific statistics do not establish globally broken critic or activation saturation. Tiny logged KL per update does not prevent accumulated argmax route changes.

Previous branch counterfactuals show three of ten target-directed actions improve 2000-step greedy discounted return but receive lower one-step critic bootstrap estimates. Other detours improve final dirt while lowering return. Thus coverage, credit assignment and objective alignment remain candidate bottlenecks, not a single proven code bug.

Five one-factor tests use identical P5 weights, seed0, 5M extra transitions, horizon10k, unchanged environment/reward and branch replay 5% unless explicitly disabled: LR 1e-6 to1e-7; gamma .999; rollout1024; replay0; entropy constant .01. Existing completed branchpoint run is the control. Gamma alters critic target; rollout alters update cadence and bootstrapping. These are measured interventions, not guaranteed fixes. Last models evaluated at10k/20k/30k, checkpoint500k. Added probabilities at the ten fixed diagnostic states allow checking whether route decisions actually improve.
