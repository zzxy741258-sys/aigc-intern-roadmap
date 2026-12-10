# w10_rerun.ps1 -- rerun every W10 experiment, one command.
#
# Usage (from project root):
#   .\scripts\w10_rerun.ps1          quick pass, ~5 min, shape check only
#   .\scripts\w10_rerun.ps1 -Full    full pass, ~35 min, 2 epochs + F1 on 200 samples
#
# Each step prints: what it verifies -> expected numbers -> elapsed seconds.
# NOTE: all text is ASCII on purpose. PowerShell 5.1 reads BOM-less UTF-8 as GBK
# and Chinese comments come out garbled.

param([switch]$Full)

$ErrorActionPreference = "Stop"
$env:HF_HUB_OFFLINE = "1"
$py = "D:\anaconda3\envs\aigc\python.exe"

function Run($title, $expect, $scriptBlock) {
    Write-Host ""
    Write-Host ("=" * 62) -ForegroundColor DarkGray
    Write-Host $title -ForegroundColor Cyan
    Write-Host ("expect: " + $expect) -ForegroundColor Yellow
    $t0 = Get-Date
    & $scriptBlock
    $sec = [int]((Get-Date) - $t0).TotalSeconds
    Write-Host ("elapsed: $sec s") -ForegroundColor DarkGray
}

# ---------- Stage 1: load and shapes ----------

Run "1/5 load 0.5B in 4bit" "after-load 0.441 GB; q_proj -> uint8, numel halved" {
    & $py src/w10_qlora_smoke.py
}

Run "2/5 4bit base + LoRA patch + one forward" "trainable% 0.2184; logits (1,6,151936); loss ~3.86" {
    & $py src/w10_qlora_lora.py
}

# ---------- Stage 2: three probes, 10 steps each ----------

$modes   = @("qlora", "lora", "full")
$expects = @("peak ~1.8 GB", "peak ~2.3 GB", "peak ~4.9 GB")

for ($i = 0; $i -lt $modes.Count; $i++) {
    $m  = $modes[$i]
    $sb = { & $py src/w10_mode_ft.py --mode $m --out "outputs/probe_$m" --bs 4 --accum 2 --maxlen 192 --max-steps 10 --no-save }.GetNewClosure()
    Run ("3/5 probe " + $m + " (10 steps)") $expects[$i] $sb
}

if (-not $Full) {
    Write-Host ""
    Write-Host "quick pass done. add -Full to reproduce 2-epoch runs and F1." -ForegroundColor Green
    Write-Host "full pass takes ~35 min. close browser and other python processes first." -ForegroundColor Green
    exit 0
}

# ---------- Stage 3: real training, 2 epochs ----------

Run "4/5 train full" "peak 4.925 GB, 211 s, eval_loss 2.793" {
    & $py src/w10_mode_ft.py --mode full --out outputs/w10_full --bs 4 --accum 2 --epochs 2 --maxlen 192
}

Run "4/5 train lora" "peak 2.293 GB, 256 s, eval_loss 2.790" {
    & $py src/w10_mode_ft.py --mode lora --out outputs/w10_lora --bs 4 --accum 2 --epochs 2 --maxlen 192
}

Run "4/5 train qlora" "peak 1.814 GB, 286 s, eval_loss 2.874" {
    & $py src/w10_mode_ft.py --mode qlora --out outputs/w10_qlora --bs 4 --accum 2 --epochs 2 --maxlen 192
}

# ---------- Stage 4: F1 on 200 samples ----------

Run "5/5 F1 base" "F1 0.2634 (P 0.4471 / R 0.2551)" {
    & $py src/w10_f1.py --model models/qwen2.5-0.5b-instruct --n 200 --bs 8 --dump outputs/f1_base.jsonl
}

Run "5/5 F1 full" "F1 0.2638" {
    & $py src/w10_f1.py --model outputs/w10_full/final --n 200 --bs 8 --dump outputs/f1_full.jsonl
}

Run "5/5 F1 lora" "F1 0.2645" {
    & $py src/w10_f1.py --model models/qwen2.5-0.5b-instruct --lora outputs/w10_lora/final --n 200 --bs 8 --dump outputs/f1_w10lora.jsonl
}

Run "5/5 F1 qlora" "F1 0.2694" {
    & $py src/w10_f1.py --model models/qwen2.5-0.5b-instruct --lora outputs/w10_qlora/final --n 200 --bs 8 --dump outputs/f1_w10qlora.jsonl
}

Write-Host ""
Write-Host "all done. the four F1 values should land in 0.263-0.270, spread < 0.01." -ForegroundColor Green
Write-Host "cross-check against notes/w10_experiments.md." -ForegroundColor Green
