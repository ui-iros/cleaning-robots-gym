"""Trace a saved deterministic PPO policy against its exact saved environment config."""
import argparse
import importlib.util
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def load_source(path):
    spec = importlib.util.spec_from_file_location("saved_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_actor(model_zip):
    """Load only the portable actor weights, avoiding cross-version SB3 deserialization."""
    with zipfile.ZipFile(model_zip) as archive:
        state = torch.load(
            io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True
        )

    def predict(observation):
        x = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            x = torch.tanh(torch.nn.functional.linear(
                x, state["mlp_extractor.policy_net.0.weight"],
                state["mlp_extractor.policy_net.0.bias"]
            ))
            x = torch.tanh(torch.nn.functional.linear(
                x, state["mlp_extractor.policy_net.2.weight"],
                state["mlp_extractor.policy_net.2.bias"]
            ))
            logits = torch.nn.functional.linear(
                x, state["action_net.weight"], state["action_net.bias"]
            )
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        return int(np.argmax(probabilities)), probabilities

    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    print(f"TRACE loading {run_dir}", flush=True)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    module = load_source(run_dir / "source_snapshot.py")
    print("TRACE source loaded", flush=True)
    config = module.TaskConfig(**manifest["config"])
    env = module.StandaloneCleaningRobotEnv(config)
    predict = load_actor(run_dir / "last_model.zip")
    print("TRACE actor loaded", flush=True)
    obs, _ = env.reset(seed=config.map_seed)

    initial_map = {str(k): int(v) for k, v in env.dirt.items()}
    events = []
    visits = Counter()
    visits_after_one = Counter()
    actions_at = defaultdict(Counter)
    all_actions = Counter()
    all_blocked = 0
    first_one_step = None
    after_one_records = []

    for step in range(config.max_steps):
        pos_before = tuple(env.pos)
        dirt_before = int(env.dirt.get(pos_before, 0))
        total_before = int(sum(env.dirt.values()))
        battery_before = float(env.battery)
        action, probs = predict(obs)
        visits[pos_before] += 1
        actions_at[pos_before][env.ACTIONS[action]] += 1
        all_actions[env.ACTIONS[action]] += 1
        if total_before == 1:
            if first_one_step is None:
                first_one_step = step
            visits_after_one[pos_before] += 1
        obs, reward, terminated, truncated, info = env.step(action)
        total_after = int(sum(env.dirt.values()))
        record = {
            "step": step + 1,
            "pos_before": pos_before,
            "pos_after": tuple(env.pos),
            "battery_before": battery_before,
            "battery_after": float(env.battery),
            "dirt_here": dirt_before,
            "total_before": total_before,
            "total_after": total_after,
            "action": env.ACTIONS[action],
            "argmax_probability": float(probs[action]),
            "clean_probability": float(probs[4]),
            "blocked": bool(info["blocked"]),
            "depleted": bool(info["battery_depleted"]),
            "reward": float(reward),
        }
        if total_after != total_before or record["depleted"]:
            events.append(record)
        all_blocked += int(record["blocked"])
        if total_before == 1:
            after_one_records.append(record)
        if terminated or truncated:
            break

    remaining = {str(k): int(v) for k, v in env.dirt.items() if v > 0}
    remaining_details = {}
    for pos, amount in env.dirt.items():
        if amount <= 0:
            continue
        relevant = [r for r in after_one_records if tuple(r["pos_before"]) == tuple(pos)]
        remaining_details[str(pos)] = {
            "amount": int(amount),
            "initial_amount": initial_map[str(pos)],
            "all_visits": visits[pos],
            "visits_after_one_left": visits_after_one[pos],
            "actions_all_visits": dict(actions_at[pos]),
            "records_after_one_left": relevant[:10],
        }
    summary = {
        "initial_map": initial_map,
        "initial_total_dirt": sum(initial_map.values()),
        "final_total_dirt": int(sum(env.dirt.values())),
        "remaining": remaining,
        "remaining_details": remaining_details,
        "first_step_with_one_left": first_one_step,
        "depletion_steps": [r["step"] for r in events if r["depleted"]],
        "clean_and_depletion_events": events,
        "actions_after_one_left": dict(Counter(r["action"] for r in after_one_records)),
        "positions_after_one_left": {str(k): v for k, v in visits_after_one.items()},
        "blocked_after_one_left": sum(r["blocked"] for r in after_one_records),
        "all_actions": dict(all_actions),
        "all_positions": {str(k): v for k, v in visits.items()},
        "all_blocked": all_blocked,
        "last_30_steps": after_one_records[-30:],
    }
    if args.compact:
        compact = {
            "final_total_dirt": summary["final_total_dirt"],
            "remaining_details": summary["remaining_details"],
            "first_step_with_one_left": summary["first_step_with_one_left"],
            "depletion_steps": summary["depletion_steps"],
            "actions_after_one_left": summary["actions_after_one_left"],
            "positions_after_one_left": summary["positions_after_one_left"],
            "blocked_after_one_left": summary["blocked_after_one_left"],
            "all_actions": summary["all_actions"],
            "all_positions": summary["all_positions"],
            "all_blocked": summary["all_blocked"],
        }
        print(json.dumps(compact, indent=2))
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
