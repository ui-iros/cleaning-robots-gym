$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$variants = @(
    [pscustomobject]@{ Code='q075a10'; Q='0.75'; Alpha=10; Bonus=0 },
    [pscustomobject]@{ Code='q050a10'; Q='0.50'; Alpha=10; Bonus=0 },
    [pscustomobject]@{ Code='q025a10'; Q='0.25'; Alpha=10; Bonus=0 },
    [pscustomobject]@{ Code='q050a20'; Q='0.50'; Alpha=20; Bonus=0 },
    [pscustomobject]@{ Code='q050a10b50'; Q='0.50'; Alpha=10; Bonus=50 }
)

foreach ($variant in $variants) {
    foreach ($seed in 0,1) {
        $account = if ($seed -eq 0) { 'chevin77' } else { 'moochy' }
        $slug = "s1-3x3-gf-$($variant.Code)-s$seed-2m"
        $dir = Join-Path $PSScriptRoot "kaggle/$slug"
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        $notebookName = "$slug.ipynb"
        $runName = "map2026_seed${seed}_h300_2m_gobs_$($variant.Code)_nopen"
        $cells = @(
            [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
                "# Stage 1 3x3 global formula - $($variant.Code) - seed $seed`n",
                "Remaining-dirt formula: -alpha * normalized_remaining^q, alpha=$($variant.Alpha), q=$($variant.Q), completion bonus=$($variant.Bonus). Global cleanliness is observed; eight adjacent cells are removed. Stay and blocked-move penalties are exactly zero."
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import subprocess, sys`n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "from pathlib import Path`n",
                "source = $sourceLiteral`n",
                "source_path = Path('/kaggle/working/kaggle_stage1_global_formula.py')`n",
                "source_path.write_text(source, encoding='utf-8')"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '3', '--seed', '$seed', '--map-seed', '2026', '--horizon', '300', '--timesteps', '2000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '25000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--stay-cost', '0', '--blocked-move-penalty', '0', '--away-charge-penalty', '2', '--reward-mode', 'remaining', '--alpha-global', '$($variant.Alpha)', '--remaining-exponent', '$($variant.Q)', '--global-completion-bonus', '$($variant.Bonus)', '--observation-mode', 'global_current', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_global_formula'], check=True)"
            ) },
            [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
                "import json`n",
                "from IPython.display import Image, display`n",
                "run_dir = Path('/kaggle/working/stage1_global_formula/3x3/$runName')`n",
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
            title="S1 3x3 GF $($variant.Code) S$seed 2M"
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
        [pscustomobject]@{ Variant=$variant.Code; Alpha=$variant.Alpha; Q=$variant.Q; Bonus=$variant.Bonus; Seed=$seed; Account=$account; Slug=$slug }
    }
}
