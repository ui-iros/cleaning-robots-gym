"""Shortcut to the old MEMORY benchmark; use viewer.py --model for new local-only runs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, choices=[4, 7], default=7)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--run-dir', type=Path, help='Run folder containing best_model.zip')
    source.add_argument('--model-path', '--model_path', type=Path, dest='model_path')
    parser.add_argument('--seed', type=int, default=1000000)
    parser.add_argument('--policy-seed', type=int, default=4242)
    parser.add_argument('--policy-mode', choices=['sampled', 'argmax'], default='sampled')
    args = parser.parse_args(argv)
    if args.seed < 0 or args.policy_seed < 0:
        parser.error('Seeds must be nonnegative')
    model = args.model_path or args.run_dir or (
        ROOT/'experiments/logs/memory/stage1_static_discrete_deterministic'/
        f'{args.grid}x{args.grid}'/'verified_200ep_seed123_memory_masked')
    import tkinter as tk
    from experiments.debug_viewer import Stage1Viewer
    root = tk.Tk()
    try:
        Stage1Viewer(root, model, args.seed, args.policy_seed, args.policy_mode, debug=True)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
