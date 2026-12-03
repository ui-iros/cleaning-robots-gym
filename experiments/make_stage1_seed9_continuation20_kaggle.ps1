$ErrorActionPreference = 'Stop'
$sourcePath = Join-Path $PSScriptRoot 'kaggle_stage1_seed9_continue.py'
$modelPath = Join-Path $PSScriptRoot 'logs/kaggle/stage1_7x7_seed9_explorefix_10m_v1/stage1/7x7/map2026_seed9_h2000_10m_explorefix_a20_stay1/last_model.zip'
$sourceLiteral = (Get-Content -LiteralPath $sourcePath -Raw) | ConvertTo-Json -Compress
$modelBase64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($modelPath))
$modelLiteral = $modelBase64 | ConvertTo-Json -Compress
$slug = 'stage1-7x7-seed9-continue-10m-to-20m'
$dir = Join-Path $PSScriptRoot "kaggle/$slug"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$notebookName = "$slug.ipynb"
$runName = 'map2026_seed9_h2000_continue_10m_to_20m'
$cells = @(
    [ordered]@{cell_type='markdown';metadata=@{};source=@(
        "# Stage 1 7x7 seed 9 diagnostic continuation: 10M to 20M`n",
        'Resume the exact 10M last model and optimizer. Keep terminal LR=1e-6 and entropy=0.003. Evaluate the last 20M model only; this diagnostic does not replace the 10M multi-seed result.'
    )},
    [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
        "import subprocess, sys`n",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numpy==2.1.3', 'stable-baselines3==2.9.2', 'gymnasium==1.2.0', 'matplotlib'], check=True)"
    )},
    [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
        "from pathlib import Path`n",
        "import base64`n",
        "source = $sourceLiteral`n",
        "model_b64 = $modelLiteral`n",
        "source_path = Path('/kaggle/working/kaggle_stage1_seed9_continue.py')`n",
        "model_path = Path('/kaggle/working/seed9_last_model_10m.zip')`n",
        "source_path.write_text(source, encoding='utf-8')`n",
        "model_path.write_bytes(base64.b64decode(model_b64))"
    )},
    [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
        "import subprocess, sys`n",
        "subprocess.run([sys.executable, '-u', str(source_path), '--grid', '7', '--seed', '9', '--map-seed', '2026', '--horizon', '2000', '--timesteps', '10000000', '--base-timesteps', '10000384', '--resume-model', str(model_path), '--n-envs', '8', '--threads', '1', '--eval-freq', '50000', '--mean-window', '100', '--stay-cost', '1.0', '--blocked-move-penalty', '0.5', '--away-charge-penalty', '2', '--ent-coef', '0.003', '--final-ent-coef', '0.003', '--learning-rate', '1e-6', '--final-learning-rate', '1e-6', '--reward-mode', 'remaining', '--run-name', '$runName', '--output-root', '/kaggle/working/stage1_seed9_continuation'], check=True)"
    )},
    [ordered]@{cell_type='code';execution_count=$null;metadata=@{};outputs=@();source=@(
        "import json`n",
        "from IPython.display import Image, display`n",
        "run_dir = Path('/kaggle/working/stage1_seed9_continuation/7x7/$runName')`n",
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
    id="chevin77/$slug"
    title='Stage1 7x7 Seed9 Continue 10M to 20M'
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
Write-Output $dir
