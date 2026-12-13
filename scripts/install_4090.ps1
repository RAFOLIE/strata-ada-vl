<#
.SYNOPSIS
  Non-destructive RTX 4090 (sm_89) Strata engine installer for Windows Strata Desktop.
.DESCRIPTION
  Stages strata.exe + draft_vocab.bin + CUDA/VC runtime DLLs into
  %LOCALAPPDATA%\Strata\custom\q4_lite-4090\ (leaving official signed components untouched),
  backs up the target Qwen4-35B-A3B model JSON config, and switches it to the custom engine
  with --prefill 8192. Use rollback_4090.ps1 to revert in one command.
#>
param(
    [string]$BinDir = "",
    [string]$ConfigPath = "",
    [int]$PrefillChunk = 8192
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir

if (-not $BinDir) {
    if (Test-Path (Join-Path $scriptDir "strata.exe")) {
        $BinDir = $scriptDir
    } elseif (Test-Path (Join-Path $rootDir "strata.exe")) {
        $BinDir = $rootDir
    } elseif (Test-Path (Join-Path $rootDir "build-4090\strata.exe")) {
        $BinDir = Join-Path $rootDir "build-4090"
    } else {
        throw "Could not locate strata.exe. Pass -BinDir <folder> or run scripts\build_4090.bat first."
    }
}

$srcExe = Join-Path $BinDir "strata.exe"
if (-not (Test-Path $srcExe)) { throw "Missing $srcExe" }

$srcVocab = Join-Path $BinDir "draft_vocab.bin"
if (-not (Test-Path $srcVocab)) {
    $cand = Join-Path $rootDir "data\draft_vocab.bin"
    if (Test-Path $cand) { $srcVocab = $cand } else { $srcVocab = "" }
}

$strataRoot = Join-Path $env:LOCALAPPDATA "Strata"
$installDir = Join-Path $strataRoot "install"
if (-not $ConfigPath) {
    $cands = Get-ChildItem -Path $installDir -Filter "strata-qwen4-35b-a3b-*.json" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "*.bak" }
    if (-not $cands) {
        throw "No strata-qwen4-35b-a3b-*.json config found under $installDir. Pass -ConfigPath explicitly."
    }
    $ConfigPath = ($cands | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}
if (-not (Test-Path $ConfigPath)) { throw "Config not found: $ConfigPath" }

# Locate official q4_lite engine component for VC runtime + strata-vision.exe (+ fallback cuBLAS DLLs)
$origEngineDir = Get-ChildItem -Path (Join-Path $strataRoot "components\shapes\q4_lite\engine") -Directory -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName

$cudaBin = ""
foreach ($c in @("$env:CUDA_PATH\bin\x64", "$env:CUDA_PATH\bin", "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64")) {
    if ($c -and (Test-Path (Join-Path $c "cublas64_13.dll"))) { $cudaBin = $c; break }
}

$dstDir = Join-Path $strataRoot "custom\q4_lite-4090"
New-Item -ItemType Directory -Force -Path $dstDir | Out-Null

Copy-Item -Force $srcExe (Join-Path $dstDir "strata.exe")
if ($srcVocab) { Copy-Item -Force $srcVocab (Join-Path $dstDir "draft_vocab.bin") }

foreach ($dll in @("cublas64_13.dll", "cublasLt64_13.dll")) {
    if (Test-Path (Join-Path $BinDir $dll)) {
        Copy-Item -Force (Join-Path $BinDir $dll) (Join-Path $dstDir $dll)
    } elseif ($cudaBin -and (Test-Path (Join-Path $cudaBin $dll))) {
        Copy-Item -Force (Join-Path $cudaBin $dll) (Join-Path $dstDir $dll)
    } elseif ($origEngineDir -and (Test-Path (Join-Path $origEngineDir $dll))) {
        Copy-Item -Force (Join-Path $origEngineDir $dll) (Join-Path $dstDir $dll)
    }
}

if ($origEngineDir) {
    foreach ($f in @("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "strata-vision.exe")) {
        $p = Join-Path $origEngineDir $f
        if (Test-Path $p) { Copy-Item -Force $p (Join-Path $dstDir $f) }
    }
}

# Backup original config before editing
$backupDir = Join-Path $strataRoot "backups\q4_lite-4090"
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$cfgLeaf = Split-Path -Leaf $ConfigPath
$origBak = Join-Path $backupDir "$cfgLeaf.orig"
if (-not (Test-Path $origBak)) {
    Copy-Item -Force $ConfigPath $origBak
}
Copy-Item -Force $ConfigPath (Join-Path $backupDir "${cfgLeaf}.${ts}.bak")

$cfg = Get-Content -Raw -Encoding UTF8 $ConfigPath | ConvertFrom-Json
$cfg.exe = Join-Path $dstDir "strata.exe"
$cfg.lib_dirs = @($dstDir)

foreach ($prop in @("args", "args_written")) {
    if ($cfg.PSObject.Properties[$prop]) {
        $arr = @($cfg.$prop)
        $idx = [Array]::IndexOf($arr, "--prefill")
        if ($idx -ge 0 -and ($idx + 1) -lt $arr.Count) {
            $arr[$idx + 1] = "$PrefillChunk"
        }
        $cfg.$prop = $arr
    }
}

$jsonOut = ($cfg | ConvertTo-Json -Depth 12) + "`n"
[System.IO.File]::WriteAllText($ConfigPath, $jsonOut, [System.Text.UTF8Encoding]::new($false))

Write-Host "[OK] Deployed RTX 4090 custom engine to: $dstDir" -ForegroundColor Green
Write-Host "[OK] Updated config: $ConfigPath" -ForegroundColor Green
Write-Host "[OK] Original config backed up to: $origBak" -ForegroundColor Cyan
Write-Host "Unload & reload the model in Strata Desktop to activate." -ForegroundColor Yellow
