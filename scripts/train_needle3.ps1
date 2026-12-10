# Reproducible Needle 3 dataset generation, LoRA fine-tuning, layer-sliced .cact export, and validation
$ErrorActionPreference = 'Stop'

$env:CACTUS_TELEMETRY = '0'

$root = Split-Path -Parent $PSScriptRoot
$parent = Split-Path -Parent $root

# Locate virtual environment (.venv inside repo root, or parent workspace)
$venvCandidates = @(
    (Join-Path $root '.venv'),
    (Join-Path $parent '.venv')
)
$venvDir = $venvCandidates | Where-Object { Test-Path (Join-Path $_ 'Scripts\python.exe') } | Select-Object -First 1
if (-not $venvDir) {
    throw "Python virtual environment not found. Create one with: uv venv --python 3.12 .venv"
}

$py = Join-Path $venvDir 'Scripts\python.exe'
$cactus = Join-Path $venvDir 'Scripts\cactus.exe'
$modelsDir = Join-Path $root 'models\needle3'
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

Write-Host "=== 1. Exporting real simulation telemetry traces from qmorph_cli ==="
$tracePath = Join-Path $modelsDir 'sim_traces.jsonl'
& (Join-Path $root 'target\release\qmorph_cli.exe') run --ticks 200 --seed 20261127 --trace-jsonl $tracePath

Write-Host "=== 2. Generating >=10,000-example dataset ==="
& $py (Join-Path $root 'tools\generate_dataset.py') --total 10500 --trace-file $tracePath

Write-Host "=== 3. Running LoRA fine-tuning on frozen needle3.safetensors ==="
$baseCkpt = Join-Path $modelsDir 'checkpoints\needle3.safetensors'
$loraOut  = Join-Path $modelsDir 'qmorph_lora.safetensors'
& $cactus finetune (Join-Path $root 'tools\train_needle_binary.jsonl') `
    --checkpoint $baseCkpt `
    --out $loraOut `
    --epochs 2 `
    --lr 4e-4 `
    --lora-rank 8 `
    --lora-alpha 16 `
    --batch-size 4 `
    --max-len 640 `
    --val-split 0.05

Write-Host "=== 4. Exporting quantized layer-sliced .cact archives ==="
foreach ($layers in @(6, 8, 12, 20)) {
    $cactOut = Join-Path $modelsDir "qmorph_needle3_${layers}L.cact"
    & $cactus build $baseCkpt --lora $loraOut --layers $layers --out $cactOut
    & $py (Join-Path $root 'tools\validate_model.py') --weights $cactOut --limit 200
}
