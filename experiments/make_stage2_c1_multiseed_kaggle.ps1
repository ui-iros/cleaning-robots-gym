$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage2_current.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

foreach ($seed in 0..9) {
    $account = if ($seed -le 4) { 'chevin77' } else { 'moochy' }
    $slug = "stage2-4x4-c1-energy-mild-seed$seed-5m"
    $runName = "map2026_seed${seed}_h500_5m_b2_energy_mild"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $cells = @(
        [ordered]@{cell_type='markdown';metadata=@{};source=@(
            "# Stage 2 C1 final multi-seed run: 4x4, seed $seed`n",
            'Locked Stage 1.5 B2 plus mild continuous energy noise. Final model only, deterministic/argmax evaluation, no checkpoint selection.'
        )},
        [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
            "import subprocess, sys`n",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
        )},
        [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
            "from pathlib import Path`n",
            "source = $sourceLiteral`n",
            "source_path = Path('/kaggle/working/kaggle_stage2_current.py')`n",
            "source_path.write_text(source, encoding='utf-8')"
        )},
        [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
            "import subprocess, sys`n",
            "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '$seed', '--map-seed', '2026', '--move-success', '0.90', '--spawn-probability', '0.01', '--dirt-increment-max', '0.05', '--dynamics-level', 'energy-mild', '--horizon', '500', '--timesteps', '5000000', '--n-envs', '8', '--threads', '1', '--validation-episodes', '32', '--eval-episodes', '100', '--stay-cost', '1.0', '--blocked-move-penalty', '0.5', '--away-charge-penalty', '2', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--reward-mode', 'remaining', '--run-name', '$runName', '--output-root', '/kaggle/working/stage2'], check=True)"
        )},
        [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
            "import json`n",
            "from IPython.display import Image, display`n",
            "run_dir = Path('/kaggle/working/stage2/4x4/$runName')`n",
            "print(json.dumps(json.loads((run_dir/'results.json').read_text()), indent=2))`n",
            "display(Image(filename=str(run_dir/'learning_curve.png')))"
        )}
    )
    $notebook = [ordered]@{
        cells=$cells
        metadata=[ordered]@{
            kernelspec=[ordered]@{display_name='Python 3';language='python';name='python3'}
            language_info=[ordered]@{name='python'}
        }
        nbformat=4
        nbformat_minor=5
    }
    $notebook | ConvertTo-Json -Depth 10 -Compress |
        Set-Content -LiteralPath (Join-Path $dir $notebookName) -Encoding utf8
    $metadata = [ordered]@{
        id="$account/$slug"
        title="Stage2 4x4 C1 Energy Mild Seed$seed 5M"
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
    $metadata | ConvertTo-Json -Depth 5 |
        Set-Content -LiteralPath (Join-Path $dir 'kernel-metadata.json') -Encoding utf8
    [pscustomobject]@{Seed=$seed;Account=$account;Slug=$slug;Path=$dir}
}
