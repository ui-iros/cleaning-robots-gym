$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage15.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$specs = foreach ($p in '098','095','090') {
    foreach ($seed in 10..12) {
        $account = if ($p -eq '098' -or ($p -eq '095' -and $seed -le 11)) { 'chevin77' } else { 'moochy' }
        [pscustomobject]@{ P = $p; Seed = $seed; Account = $account }
    }
}

foreach ($spec in $specs) {
    $pText = @{ '098'='0.98'; '095'='0.95'; '090'='0.90' }[$spec.P]
    $slug = "stage15-4x4-p$($spec.P)-seed$($spec.Seed)-3m"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $runName = "map2026_seed$($spec.Seed)_h500_3m_move$($spec.P)"
    $cells = @(
        [ordered]@{ cell_type='markdown'; metadata=@{}; source=@("# Stage 1.5 Phase A 4x4 - move success $pText - seed $($spec.Seed)`n", 'Only movement stochasticity changes. Static dirt, deterministic energy/cleaning, Stage 1 reward/PPO, and last-model-only protocol are retained.') },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@("import subprocess, sys`n", "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)") },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@("from pathlib import Path`n", "source = $sourceLiteral`n", "source_path = Path('/kaggle/working/kaggle_stage15.py')`n", "source_path.write_text(source, encoding='utf-8')") },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@("import subprocess, sys`n", "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '$($spec.Seed)', '--map-seed', '2026', '--move-success', '$pText', '--horizon', '500', '--timesteps', '3000000', '--n-envs', '8', '--threads', '1', '--validation-episodes', '32', '--eval-episodes', '100', '--stay-cost', '1.0', '--blocked-move-penalty', '0.5', '--away-charge-penalty', '2', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--reward-mode', 'remaining', '--run-name', '$runName', '--output-root', '/kaggle/working/stage15'], check=True)") },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@("import json`n", "from IPython.display import Image, display`n", "run_dir = Path('/kaggle/working/stage15/4x4/$runName')`n", "print(json.dumps(json.loads((run_dir/'results.json').read_text()), indent=2))`n", "display(Image(filename=str(run_dir/'learning_curve.png')))") }
    )
    $notebook = [ordered]@{ cells=$cells; metadata=[ordered]@{ kernelspec=[ordered]@{display_name='Python 3';language='python';name='python3'};language_info=[ordered]@{name='python'} }; nbformat=4; nbformat_minor=5 }
    $notebook | ConvertTo-Json -Depth 10 -Compress | Set-Content -LiteralPath (Join-Path $dir $notebookName) -Encoding utf8
    $metadata = [ordered]@{ id="$($spec.Account)/$slug"; title="Stage15 4x4 P$($spec.P) Seed$($spec.Seed) 3M"; code_file=$notebookName; language='python'; kernel_type='notebook'; is_private=$true; enable_gpu=$false; enable_tpu=$false; enable_internet=$true; dataset_sources=@(); competition_sources=@(); kernel_sources=@() }
    $metadata | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $dir 'kernel-metadata.json') -Encoding utf8
    [pscustomobject]@{ P=$pText; Seed=$spec.Seed; Account=$spec.Account; Slug=$slug }
}
