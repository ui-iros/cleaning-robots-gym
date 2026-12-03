$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage15b.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$levels = @(
    [pscustomobject]@{ Name='b1'; Spawn='0.005'; Increment='0.02' },
    [pscustomobject]@{ Name='b2'; Spawn='0.01';  Increment='0.05' },
    [pscustomobject]@{ Name='b3'; Spawn='0.02';  Increment='0.05' }
)

$specs = foreach ($level in $levels) {
    foreach ($seed in 10..12) {
        # Five jobs on the first account and four on the second account.
        $account = if ($level.Name -eq 'b1' -or ($level.Name -eq 'b2' -and $seed -le 11)) {
            'chevin77'
        } else {
            'moochy'
        }
        [pscustomobject]@{
            Level=$level.Name
            Spawn=$level.Spawn
            Increment=$level.Increment
            Seed=$seed
            Account=$account
        }
    }
}

foreach ($spec in $specs) {
    $slug = "stage15b-4x4-$($spec.Level)-seed$($spec.Seed)-5m"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $runName = "map2026_seed$($spec.Seed)_h500_5m_move090_$($spec.Level)"
    $cells = @(
        [ordered]@{
            cell_type='markdown'; metadata=@{}; source=@(
                "# Stage 1.5 Phase B 4x4 - $($spec.Level) - seed $($spec.Seed)`n",
                "Movement success is 0.90. Dirt growth uses event probability $($spec.Spawn) per cleanable cell-step and increment U(0, $($spec.Increment)). The final model is evaluated with deterministic/argmax actions; no checkpoint selection is used."
            )
        },
        [ordered]@{
            cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import subprocess, sys`n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
            )
        },
        [ordered]@{
            cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "from pathlib import Path`n",
                "source = $sourceLiteral`n",
                "source_path = Path('/kaggle/working/kaggle_stage15b.py')`n",
                "source_path.write_text(source, encoding='utf-8')"
            )
        },
        [ordered]@{
            cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import subprocess, sys`n",
                "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '$($spec.Seed)', '--map-seed', '2026', '--move-success', '0.90', '--spawn-probability', '$($spec.Spawn)', '--dirt-increment-max', '$($spec.Increment)', '--horizon', '500', '--timesteps', '5000000', '--n-envs', '8', '--threads', '1', '--validation-episodes', '32', '--eval-episodes', '100', '--stay-cost', '1.0', '--blocked-move-penalty', '0.5', '--away-charge-penalty', '2', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--reward-mode', 'remaining', '--run-name', '$runName', '--output-root', '/kaggle/working/stage15b'], check=True)"
            )
        },
        [ordered]@{
            cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import json`n",
                "from IPython.display import Image, display`n",
                "run_dir = Path('/kaggle/working/stage15b/4x4/$runName')`n",
                "print(json.dumps(json.loads((run_dir/'results.json').read_text()), indent=2))`n",
                "display(Image(filename=str(run_dir/'learning_curve.png')))"
            )
        }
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
        id="$($spec.Account)/$slug"
        title="Stage15B 4x4 $($spec.Level.ToUpper()) Seed$($spec.Seed) 5M"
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
    [pscustomobject]@{
        Level=$spec.Level
        Seed=$spec.Seed
        Account=$spec.Account
        Slug=$slug
    }
}
