$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$variants = @(
    [pscustomobject]@{ Code='m0075'; Cost='0.075' },
    [pscustomobject]@{ Code='m010'; Cost='0.10' },
    [pscustomobject]@{ Code='m020'; Cost='0.20' },
    [pscustomobject]@{ Code='m050'; Cost='0.50' },
    [pscustomobject]@{ Code='m100'; Cost='1.00' }
)

foreach ($variant in $variants) {
    foreach ($seed in 0,1) {
        $account = if ($seed -eq 0) { 'chevin77' } else { 'moochy' }
        $slug = "s1-3x3-mc-$($variant.Code)-s$seed-2m"
        $dir = Join-Path $PSScriptRoot "kaggle/$slug"
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        $notebookName = "$slug.ipynb"
        $runName = "map2026_seed${seed}_h300_2m_gobs_q050a10b50_$($variant.Code)_nopen"
        $cells = @(
            [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
                "# Stage 1 3x3 move-cost sweep - $($variant.Code) - seed $seed`n",
                "Winning global formula is locked: alpha=10, q=0.5, full-clean bonus=50. Move cost=$($variant.Cost). Stay and blocked-move penalties remain exactly zero. The same move cost applies to valid and blocked commands."
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import subprocess, sys`n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "from pathlib import Path`n",
                "source = $sourceLiteral`n",
                "source_path = Path('/kaggle/working/kaggle_stage1_move_cost.py')`n",
                "source_path.write_text(source, encoding='utf-8')"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '3', '--seed', '$seed', '--map-seed', '2026', '--horizon', '300', '--timesteps', '2000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '25000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--move-cost', '$($variant.Cost)', '--stay-cost', '0', '--blocked-move-penalty', '0', '--away-charge-penalty', '2', '--reward-mode', 'remaining', '--alpha-global', '10', '--remaining-exponent', '0.5', '--global-completion-bonus', '50', '--observation-mode', 'global_current', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_move_cost'], check=True)"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import json`n",
                "from IPython.display import Image, display`n",
                "run_dir = Path('/kaggle/working/stage1_move_cost/3x3/$runName')`n",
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
            title="S1 3x3 MC $($variant.Code) S$seed 2M"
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
        [pscustomobject]@{ MoveCost=$variant.Cost; Seed=$seed; Account=$account; Slug=$slug }
    }
}
