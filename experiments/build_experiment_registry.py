"""Build a searchable local registry from downloaded Kaggle experiment artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs" / "kaggle"
OUT = ROOT / "reports" / "experiment_registry.json"

rows = []
for manifest_path in sorted(LOGS.rglob("manifest.json")):
    run_dir = manifest_path.parent
    result_path = run_dir / "results.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        rows.append({"run_dir": str(run_dir), "status": "manifest_error", "error": str(exc)})
        continue
    result = {}
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            result = {"result_error": str(exc)}
    config = manifest.get("config", {})
    final = result.get("final_policy", {}) if isinstance(result, dict) else {}
    rows.append({
        "run_dir": str(run_dir.relative_to(LOGS)),
        "run_name": manifest.get("run_name") or run_dir.name,
        "grid_size": config.get("grid_size"),
        "map_seed": config.get("map_seed"),
        "train_seed": manifest.get("seed", manifest.get("train_seed")),
        "timesteps": result.get("actual_timesteps", manifest.get("timesteps")),
        "training_seconds": result.get("training_seconds"),
        "initial_battery": config.get("initial_battery"),
        "max_steps": config.get("max_steps"),
        "reward_mode": config.get("reward_mode"),
        "alpha_global": config.get("alpha_global"),
        "observation_mode": config.get("observation_mode"),
        "replay_probability": config.get("replay_probability"),
        "gamma": manifest.get("gamma", config.get("gamma")),
        "gae_lambda": manifest.get("gae_lambda", config.get("gae_lambda")),
        "learning_rate": manifest.get("learning_rate"),
        "parent_sha256": manifest.get("parent_sha256"),
        "remaining_dirt": final.get("remaining_dirt"),
        "success_rate": final.get("success_rate"),
        "depletions": final.get("depletions"),
        "has_last_model": (run_dir / "last_model.zip").exists(),
        "has_checkpoints": (run_dir / "checkpoints").exists(),
        "has_learning_curve": any((run_dir / name).exists() for name in ("learning_curve.png", "learning_curve.csv", "policy_eval.csv")),
        "has_source_snapshot": (run_dir / "source_snapshot.py").exists(),
    })

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps({
    "generated_from": str(LOGS),
    "run_count": len(rows),
    "fields": "Each row is one downloaded run; run_dir is relative to experiments/logs/kaggle.",
    "runs": rows,
}, indent=2), encoding="utf-8")
print(json.dumps({"run_count": len(rows), "output": str(OUT)}))
