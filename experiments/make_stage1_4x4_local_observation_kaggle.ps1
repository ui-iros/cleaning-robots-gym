$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'kaggle_stage1.py') -Raw
$sourceLiteral = $source | ConvertTo-Json -Compress

$variants = @(
    [pscustomobject]@{ Code='local-q070'; Observation='local'; Q='0.70' },
    [pscustomobject]@{ Code='local-q075'; Observation='local'; Q='0.75' },
    [pscustomobject]@{ Code='local-q080'; Observation='local'; Q='0.80' },
    [pscustomobject]@{ Code='localglobal-q075'; Observation='local_global'; Q='0.75' },
    [pscustomobject]@{ Code='localglobal-q080'; Observation='local_global'; Q='0.80' }
)

foreach ($variant in $variants) {
    $slug = "s1-4x4-$($variant.Code)-3m"
    $dir = Join-Path $PSScriptRoot "kaggle/$slug"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $notebookName = "$slug.ipynb"
    $runName = "map2026_seed0_h500_3m_$($variant.Code)_a10b50_m005_nopen"
    $description = if ($variant.Observation -eq 'local') {
        'State contains the local 3x3 dirt neighborhood and relative dock; global cleanliness remains a reward only.'
    } else {
        'State contains the local 3x3 dirt neighborhood, global cleanliness, and relative dock.'
    }
    $cells = @(
        [ordered]@{ cell_type='markdown'; metadata=@{}; source=@(
            "# Stage 1 4x4 local observation diagnostic - $($variant.Code)`n",
            "$description Stay and blocked-move reward penalties are zero; Stay physical energy remains 0.1."
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import subprocess, sys`n",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "from pathlib import Path`n",
            "source = $sourceLiteral`n",
            "source_path = Path('/kaggle/working/kaggle_stage1_4x4_local.py')`n",
            "source_path.write_text(source, encoding='utf-8')"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '4', '--seed', '0', '--map-seed', '2026', '--horizon', '500', '--timesteps', '3000000', '--n-envs', '8', '--threads', '1', '--eval-freq', '50000', '--learning-rate', '1e-4', '--final-learning-rate', '1e-6', '--ent-coef', '0.003', '--final-ent-coef', '0.0003', '--move-cost', '0.05', '--stay-cost', '0', '--blocked-move-penalty', '0', '--away-charge-penalty', '2', '--reward-mode', 'remaining', '--alpha-global', '10', '--remaining-exponent', '$($variant.Q)', '--global-completion-bonus', '50', '--observation-mode', '$($variant.Observation)', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_4x4_local_diagnostic'], check=True)"
        ) },
        [ordered]@{ cell_type='code'; execution_count=$null; metadata=@{}; outputs=@(); source=@(
            "import json`n",
            "from IPython.display import Image, display`n",
            "run_dir = Path('/kaggle/working/stage1_4x4_local_diagnostic/4x4/$runName')`n",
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
        title="S1 4x4 $($variant.Code) 3M"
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
    [pscustomobject]@{ Variant=$variant.Code; Observation=$variant.Observation; Q=$variant.Q; Seed=0; Slug=$slug }
}
