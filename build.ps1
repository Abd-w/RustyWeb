# Builds RustyWeb on Windows and puts everything it needs to run in dist\RustyWeb.
#
#   .\build.ps1                       optimized build
#   .\build.ps1 -Profile production   smaller and faster program, much slower build
#   .\build.ps1 -Zip                  also makes dist\RustyWeb.zip
param(
    [ValidateSet("release", "production")] [string] $Profile = "release",
    [switch] $Zip
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# LLVM's installer does not put itself on PATH.
$llvm = Join-Path $env:ProgramFiles "LLVM\bin"
if (-not (Get-Command clang-cl -ErrorAction SilentlyContinue) -and (Test-Path $llvm)) {
    $env:PATH = "$llvm;$env:PATH"
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = $null
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -property installationPath `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.ATL
}

$missing = @()
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $missing += "Rust:   winget install Rustlang.Rustup"
}
if (-not (Get-Command clang-cl -ErrorAction SilentlyContinue)) {
    $missing += "LLVM:   winget install LLVM.LLVM"
}
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $missing += "CMake:  winget install Kitware.CMake"
}
if (-not $vs) {
    $missing += "Visual Studio Build Tools with C++ and ATL: winget install Microsoft.VisualStudio.2022.BuildTools --override " +
        "`"--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --add Microsoft.VisualStudio.Component.VC.ATL`""
}
if ($missing) {
    Write-Host "Install these first, then open a new terminal and run this script again:`n"
    $missing | ForEach-Object { Write-Host "  $_" }
    exit 1
}

if (-not $env:LIBCLANG_PATH) {
    $env:LIBCLANG_PATH = Split-Path (Get-Command clang-cl).Source
}
# Uses the assembled files that come with the crypto library, so NASM is not needed.
$env:AWS_LC_SYS_PREBUILT_NASM = "1"
# The build makes deep folders, and some of its tools fail on paths over 260 characters.
if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:SystemDrive "\rustyweb-build"
}

cargo build --locked --profile $Profile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$built = Join-Path $env:CARGO_TARGET_DIR $Profile
$dist = Join-Path $PSScriptRoot "dist\RustyWeb"
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item (Join-Path $built "rustyweb.exe") $dist

# Servo draws through ANGLE, which the build leaves in a folder of its own.
foreach ($name in "libEGL.dll", "libGLESv2.dll") {
    $dll = Get-ChildItem (Join-Path $built "build") -Recurse -Filter $name |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $dll) { throw "$name was not built" }
    Copy-Item $dll.FullName $dist
}

# The C++ runtime, so that the program also starts on a PC without Visual Studio.
$runtime = Get-ChildItem (Join-Path $vs "VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT") -Directory |
    Sort-Object FullName | Select-Object -Last 1
if (-not $runtime) { throw "the Visual C++ runtime files were not found in $vs" }
foreach ($name in "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll") {
    Copy-Item (Join-Path $runtime.FullName $name) $dist
}

if ($Zip) {
    Compress-Archive $dist (Join-Path $PSScriptRoot "dist\RustyWeb.zip") -Force
}
Write-Host "`nDone: $dist\rustyweb.exe"
