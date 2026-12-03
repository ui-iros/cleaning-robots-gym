$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

foreach ($seed in 0..9) {
    $account = if ($seed -le 4) { 'chevin77' } else { 'moochy' }
    $slug = "s1-4x4-gf-m020-s$seed-3m"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $runName = "map2026_seed${seed}_h500_3m_local_q050a10b50_m020_nopen"
    $cells = @(
        [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
            "# Stage 1 4x4 transfer - normal local observation - seed $seed`n",
            'The successful 3x3 reward is transferred to 4x4: remaining exponent 0.5, alpha 10, full-clean bonus 50, and move cost 0.20. Observation is restored to the normal 14-feature local 3x3 neighborhood; global cleanliness is reward only and is not in the state. Stay and blocked-move penalties are exactly zero.'
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import subprocess, sys`n",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "from pathlib import Path`n",
            "source = $sourceLiteral`n",
            "source_path = Path('/kaggle/working/kaggle_stage1_4x4_transfer.py')`n",
            "source_path.write_text(source, encoding='utf-8')"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '$seed', '--map-seed', '2026', '--horizon', '500', '--timesteps', '3000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '50000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--move-cost', '0.20', '--stay-cost', '0', '--blocked-move-penalty', '0', '--away-charge-penalty', '2', '--reward-mode', 'remaining', '--alpha-global', '10', '--remaining-exponent', '0.5', '--global-completion-bonus', '50', '--observation-mode', 'local', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_4x4_transfer'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import json`n",
            "from IPython.display import Image, display`n",
            "run_dir = Path('/kaggle/working/stage1_4x4_transfer/4x4/$runName')`n",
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
        id="$account/$slug"
        title="S1 4x4 GF M020 S$seed 3M"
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
    [pscustomobject]@{ Seed=$seed; Account=$account; Slug=$slug }
}
