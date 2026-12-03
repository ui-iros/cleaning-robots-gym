$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$slug = 'stage1-4x4-rem-a20-nopen-seed0-3m'
$dir = Join-Path $PSScriptRoot "kaggle/$slug"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$notebookName = "$slug.ipynb"
$runName = 'map2026_seed0_h500_3m_remaining_a20_no_action_penalties'

$config = [ordered]@{
    map_seed=2026; grid_size=4; max_steps=500; dmax=3.0; capacity=100.0
    movement_success_probability=1.0
    move_energy=@(1.0,1.0); clean_energy=@(2.0,2.0); stay_energy=@(0.1,0.1)
    charge_gain=@(5.0,5.0); cleaning_amount=@(1.0,1.0); dirt_increment=@(0.0,0.0)
    dirt_weights=@(1.0,0.6,0.3,0.0); initial_battery=@(100.0,100.0)
    initial_dirt_probs=@(0.45,0.25,0.20,0.10)
    move_cost=0.05; blocked_move_penalty=0.0; stay_cost=0.0; clean_cost=0.1
    alpha_clean=15.0; waste_penalty=2.0; dock_clean_penalty=2.0
    charge_cost=0.05; full_charge_penalty=2.0; away_charge_penalty=2.0
    relocation_cost=60.0; alpha_global=20.0; reward_mode='remaining'; near_clean_fraction=0.05
}
$configLiteral = ($config | ConvertTo-Json -Depth 5 -Compress) | ConvertTo-Json -Compress

$cells = @(
    [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
        "# Stage 1 diagnostic: remaining alpha 20, no Stay/blocked penalties`n",
        '4x4 fixed map, seed 0, horizon 500, 3M transitions. This isolates whether a stronger remaining-dirt penalty can produce exploration and full cleaning without Stay or blocked-move shaping. Last model only; deterministic argmax evaluation.'
    ) },
    [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
        "import subprocess, sys`n",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
    ) },
    [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
        "from pathlib import Path`n",
        "source = $sourceLiteral`n",
        "source_path = Path('/kaggle/working/kaggle_stage1.py')`n",
        "source_path.write_text(source, encoding='utf-8')`n",
        "config_path = Path('/kaggle/working/task_config.json')`n",
        "config_path.write_text($configLiteral, encoding='utf-8')"
    ) },
    [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
        "subprocess.run([sys.executable, '-u', str(source_path), '--config', str(config_path), '--seed', '0', '--timesteps', '3000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '50000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--reward-mode', 'remaining', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1'], check=True)"
    ) },
    [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
        "import json`n",
        "from IPython.display import Image, display`n",
        "run_dir = Path('/kaggle/working/stage1/4x4/$runName')`n",
        "print(json.dumps(json.loads((run_dir/'results.json').read_text()), indent=2))`n",
        "display(Image(filename=str(run_dir/'learning_curve.png')))"
    ) }
)
$notebook = [ordered]@{
    cells=$cells
    metadata=[ordered]@{ kernelspec=[ordered]@{display_name='Python 3';language='python';name='python3'}; language_info=[ordered]@{name='python'} }
    nbformat=4
    nbformat_minor=5
}
$notebook | ConvertTo-Json -Depth 10 -Compress | Set-Content -LiteralPath (Join-Path $dir $notebookName) -Encoding utf8

$metadata = [ordered]@{
    id="chevin77/$slug"
    title='Stage1 4x4 Rem A20 Nopen Seed0 3M'
    code_file=$notebookName
    language='python'
    kernel_type='notebook'
    is_private=$true
    enable_gpu=$false
    enable_tpu=$false
    enable_internet=$true
    dataset_sources=@()
    competition_sources=@()
    kernel_sources=@()
}
$metadata | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $dir 'kernel-metadata.json') -Encoding utf8

[pscustomobject]@{ Account='chevin77'; Slug=$slug; Directory=$dir }
