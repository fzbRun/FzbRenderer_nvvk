# Build the offline FLIP runner without touching the main CMake project.
#
# The runner reuses every object file of the already-built FzbRenderer_nvvk target except main.obj
# and adds src/feature/FLIP/offline/flip_offline_main.cpp. The compiler/linker command lines are
# taken verbatim from the MSBuild tlogs of the existing build, so the runner is compiled with
# exactly the same include paths / defines / libraries as the renderer.
#
# Prerequisites:
#   * the Release target has been built at least once (cmake --build build --config Release --target FzbRenderer_nvvk)
#   * the Visual Studio generator was used (the tlogs only exist for that generator)
#
# Usage:
#   pwsh src/feature/FLIP/offline/build_flip_offline.ps1 [-VSInstance "C:\D\Visual studio\IDE"]
#
param(
    [string]$VSInstance = "C:\D\Visual studio\IDE",
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$build = Join-Path $repo "build"
$projectDir = Join-Path $build "FzbRenderer_nvvk.dir"
$tlogDir = Join-Path $projectDir "$Configuration\FzbRenderer_nvvk.tlog"
$clTlog = Join-Path $tlogDir "CL.command.1.tlog"
$linkTlog = Join-Path $tlogDir "link.command.1.tlog"
foreach ($p in @($clTlog, $linkTlog)) {
    if (-not (Test-Path $p)) { throw "Missing $p. Build the FzbRenderer_nvvk target with the Visual Studio generator first." }
}

$vcvars = Join-Path $VSInstance "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $VSInstance" }

$objDir = Join-Path $build "FLIP_OFFLINE"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null
$outDir = Join-Path $build "flip_offline"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# --- compile: reuse the first CL command of the project, swap source and /Fo,/Fd ---
$clLines = [System.IO.File]::ReadAllText($clTlog, [System.Text.Encoding]::Unicode) -split "`r?`n"
$clCmd = "cl /DFLIP_OFFLINE_RUNNER " + $clLines[1]
$source = Join-Path $PSScriptRoot "flip_offline_main.cpp"
$clCmd = $clCmd -replace '/Fo"[^"]*\\\\"', '/Fo"FLIP_OFFLINE\\"'
$clCmd = $clCmd -replace '/Fd"[^"]*\.PDB"', '/Fd"FLIP_OFFLINE\VC143.PDB"'
$clCmd = $clCmd -replace '[A-Za-z]:\\[^ ]*\.CPP\s*$', $source

$compileBat = Join-Path $build "logs\compile_flip_offline.bat"
@"
@echo off
call "$vcvars" >nul 2>&1
cd /d "$build"
$clCmd
"@ | Set-Content -Encoding Default $compileBat
cmd /c "$compileBat"
if ($LASTEXITCODE -ne 0) { throw "compile failed ($LASTEXITCODE)" }

# --- link: reuse the project link command, drop main.obj, add the runner object ---
$linkLines = [System.IO.File]::ReadAllText($linkTlog, [System.Text.Encoding]::Unicode) -split "`r?`n" | Where-Object { $_.Trim() -ne "" }
$linkCmd = ($linkLines[1..($linkLines.Count - 1)] -join ' ')
$linkCmd = $linkCmd -replace '(?i)FZBRENDERER_NVVK\.DIR\\RELEASE\\MAIN\.OBJ\s*', ''
$outExe = Join-Path $outDir "flip_offline.exe"
$linkCmd = $linkCmd -replace '(?i)/OUT:"[^"]*"', ("/OUT:`"$outExe`"")
$linkCmd = $linkCmd -replace '(?i)/PDB:"[^"]*"', ("/PDB:`"$outDir\flip_offline.pdb`"")
$linkCmd = $linkCmd -replace '(?i)/IMPLIB:"[^"]*"', ("/IMPLIB:`"$outDir\flip_offline.lib`"")
$linkCmd = $linkCmd + ' FLIP_OFFLINE\flip_offline_main.obj'

$linkBat = Join-Path $build "logs\link_flip_offline.bat"
@"
@echo off
call "$vcvars" >nul 2>&1
cd /d "$build"
link $linkCmd
"@ | Set-Content -Encoding Default $linkBat
cmd /c "$linkBat"
if ($LASTEXITCODE -ne 0) { throw "link failed ($LASTEXITCODE)" }

# The runner uses TARGET_EXE_TO_SOURCE_DIRECTORY="../../" compiled into the objects, so it works
# from build/flip_offline just like it does from _bin/Release. The CUDA / TensorRT / Aftermath DLLs
# live in _bin/<Config>, so copy the runner there as well.
$binDir = Join-Path $repo "_bin\$Configuration"
if (Test-Path $binDir) {
    Copy-Item $outExe (Join-Path $binDir "flip_offline.exe") -Force
    Write-Host "Built $outExe"
    Write-Host "Copied to $(Join-Path $binDir 'flip_offline.exe') (run it from there so the DLLs resolve)"
} else {
    Write-Host "Built $outExe"
}
