"""Open an experiment ZIP; infer grid, observations and rewards from its run metadata."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', '--model-path', '--model_path', dest='model', type=Path,
                        help='Any supported checkpoint ZIP (best, last, or intermediate)')
    parser.add_argument('--run-dir', type=Path,
                        help='Metadata folder for a relocated ZIP; alone opens its best_model.zip')
    parser.add_argument('--seed', type=int, default=1000000, help='Rollout environment seed, not training seed')
    parser.add_argument('--policy-seed', type=int, default=4242)
    parser.add_argument('--policy-mode', choices=['sampled','argmax'], default='sampled')
    parser.add_argument('--spawn-probability',type=float,default=None,
                        help='Viewer-only dirt event probability override; also supported for static checkpoints')
    args = parser.parse_args(argv)
    if args.seed < 0 or args.policy_seed < 0:
        parser.error('Seeds must be nonnegative')
    if args.spawn_probability is not None and not 0 <= args.spawn_probability <= 1:
        parser.error('Spawn probability must be between 0 and 1')
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from experiments.debug_viewer import ExperimentViewer
    root = tk.Tk()
    root.withdraw()
    model = args.model or (args.run_dir/'best_model.zip' if args.run_dir else None)
    if model is None:
        selected = filedialog.askopenfilename(parent=root,title='Choose experiment checkpoint ZIP',
                    initialdir=str(ROOT/'experiments/logs'),filetypes=[('Model checkpoint','*.zip')])
        if not selected:
            root.destroy()
            return 0
        model = Path(selected)
    try:
        ExperimentViewer(root,model,args.seed,args.policy_seed,args.policy_mode,debug=True,run_dir=args.run_dir,
                         spawn_probability=args.spawn_probability)
    except Exception as exc:
        messagebox.showerror('Cannot load experiment',str(exc),parent=root)
        root.destroy()
        return 1
    root.deiconify()
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
