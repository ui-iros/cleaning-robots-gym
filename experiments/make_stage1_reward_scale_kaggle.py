"""Generate matched seed-zero reward-scale diagnostics for Kaggle."""
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--observation-mode', choices=['local', 'local_global'], default='local',
                    help='Paper observation uses local (14 features); local_global reproduces the earlier diagnostic')
args = parser.parse_args()
variant = 'local14-' if args.observation_mode == 'local' else ''
source = (ROOT / 'kaggle_stage1.py').read_text(encoding='utf-8')
for scale, label in [(1.0, '1'), (0.1, '01'), (0.01, '001')]:
    slug = f's1-4x4-{variant}rscale-{label}-s0-3m'
    directory = ROOT / 'kaggle' / slug
    directory.mkdir(parents=True, exist_ok=True)
    arguments = [
        '--grid', '4', '--seed', '0', '--map-seed', '2026',
        '--horizon', '500', '--timesteps', '3000000', '--n-envs', '8',
        '--threads', '1', '--eval-freq', '50000', '--learning-rate', '1e-4',
        '--final-learning-rate', '1e-6', '--ent-coef', '0.003',
        '--final-ent-coef', '0.0003', '--move-cost', '0.005',
        '--stay-cost', '0', '--blocked-move-penalty', '0',
        '--reward-mode', 'remaining', '--alpha-global', '20',
        '--remaining-exponent', '1', '--global-completion-bonus', '0',
        '--observation-mode', args.observation_mode, '--stagnation-beta', '0',
        '--reward-scale', str(scale), '--run-name', slug,
        '--output-root', '/kaggle/working/stage1_reward_scale',
    ]
    code = (
        'import subprocess, sys\nfrom pathlib import Path\n'
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', "
        "'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)\n"
        "path = Path('/kaggle/working/kaggle_stage1.py')\n"
        f'path.write_text({source!r}, encoding="utf-8")\n'
        f'subprocess.run([sys.executable, "-u", str(path)] + {arguments!r}, check=True)\n'
    )
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3')),
        cells=[dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True))])
    (directory / 'run.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
    remote_slug = f's1-4x4-{variant}reward-scale-{str(scale).replace(".", "-")}-seed0-3m'
    title = f'S1 4x4 {variant.replace("-", " ")}reward scale {scale} seed0 3M'
    metadata = dict(id=f'chevin77/{remote_slug}', title=title,
                    code_file='run.ipynb', language='python', kernel_type='notebook',
                    is_private=True, enable_gpu=False, enable_tpu=False,
                    enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    print(directory)
