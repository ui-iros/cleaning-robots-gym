import json
from pathlib import Path

p = Path("logs/policy_quality_v2")
a2c = json.loads((p / "policy_quality_a2c.json").read_text(encoding="utf-8"))
sac = json.loads((p / "policy_quality_sac.json").read_text(encoding="utf-8"))

def all_rewards_same(run):
    rewards = [ep["reward"] for ep in run["runs"][0]["episode_metrics"]]
    return len(set(rewards)) == 1, rewards[:10]

same_sac, sac_sample = all_rewards_same(sac)
same_a2c, a2c_sample = all_rewards_same(a2c)

print("SAC rewards all same?:", same_sac, "sample:", sac_sample)
print("A2C rewards all same?:", same_a2c, "sample:", a2c_sample)

# compare non-reward fields for first run/seed
s_eps = sac["runs"][0]["episode_metrics"]
a_eps = a2c["runs"][0]["episode_metrics"]

mismatch_count = 0
for i, (s,e) in enumerate(zip(s_eps, a_eps)):
    # compare keys except reward
    for k in s:
        if k == "reward": 
            continue
        if s[k] != e.get(k):
            print(f"Mismatch at episode {i+1} key {k}: SAC={s[k]}  A2C={e.get(k)}")
            mismatch_count += 1
            break

print("Total episodes with mismatch (non-reward):", mismatch_count)