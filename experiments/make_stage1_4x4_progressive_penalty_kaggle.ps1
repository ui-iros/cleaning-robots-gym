$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$variants = @(
    [pscustomobject]@{ Code='m000-b0'; Move='0'; Beta='0'; Seed=0 },
    [pscustomobject]@{ Code='m0005-b0'; Move='0.005'; Beta='0'; Seed=0 },
    [pscustomobject]@{ Code='m001-b0'; Move='0.01'; Beta='0'; Seed=0 },
    [pscustomobject]@{ Code='m0005-b1'; Move='0.005'; Beta='1'; Seed=0 },
    [pscustomobject]@{ Code='m0005-b2'; Move='0.005'; Beta='2'; Seed=0 },
    [pscustomobject]@{ Code='m0005-b2-s1'; Move='0.005'; Beta='2'; Seed=1 }
)

foreach ($variant in $variants) {
    $slug = "s1-4x4-prog-$($variant.Code)-3m"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $runName = "map2026_seed$($variant.Seed)_h500_3m_localglobalstag_q075a10b50_$($variant.Code)_nopen"
    $cells = @(
        [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
            "# Stage 1 4x4 progressive no-clean diagnostic - $($variant.Code)`n",
            "Local 3x3, global cleanliness, relative dock, and capped steps-since-clean are observed. Beta=$($variant.Beta), cap=50, move cost=$($variant.Move). Stay and blocked-move penalties remain zero."
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import subprocess, sys`n",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "from pathlib import Path`n",
            "source = $sourceLiteral`n",
            "source_path = Path('/kaggle/working/kaggle_stage1_4x4_progressive.py')`n",
            "source_path.write_text(source, encoding='utf-8')"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '$($variant.Seed)', '--map-seed', '2026', '--horizon', '500', '--timesteps', '3000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '50000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--move-cost', '$($variant.Move)', '--stay-cost', '0', '--blocked-move-penalty', '0', '--away-charge-penalty', '2', '--reward-mode', 'remaining', '--alpha-global', '10', '--remaining-exponent', '0.75', '--global-completion-bonus', '50', '--observation-mode', 'local_global_stagnation', '--stagnation-beta', '$($variant.Beta)', '--stagnation-cap', '50', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_4x4_progressive'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import json`n",
            "from IPython.display import Image, display`n",
            "run_dir = Path('/kaggle/working/stage1_4x4_progressive/4x4/$runName')`n",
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
        id="chevin77/s1-4x4-progressive-$($variant.Code)-3m"
        title="S1 4x4 progressive $($variant.Code) 3M"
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
    [pscustomobject]@{ Variant=$variant.Code; Move=$variant.Move; Beta=$variant.Beta; Cap=50; Seed=$variant.Seed; Slug=$slug }
}
