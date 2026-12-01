# ==========================================================================
# Developer shell for the C++ build (Windows, clang-cl)
# ==========================================================================
# Usage, from the repo root in PowerShell:
#     . .\scripts\dev_shell.ps1
#     pip install --no-build-isolation -e .
#     pytest
#
# Loads the Visual Studio x64 build environment (compiler, linker, Windows SDK),
# puts clang-cl, CMake and Ninja on PATH, and activates the boopsboops venv.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

# --- Visual Studio x64 environment ---
$vsInstaller = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"
$env:PATH = $vsInstaller + ";" + $env:PATH
$vswhere = Join-Path $vsInstaller "vswhere.exe"
$vsPath = & $vswhere -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw "Visual Studio C++ build tools not found"
}
Import-Module (Join-Path $vsPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll")
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null

# --- clang-cl (LLVM shipped with Visual Studio) ahead of everything else ---
$env:PATH = (Join-Path $vsPath "VC\Tools\Llvm\x64\bin") + ";" + $env:PATH

# --- vcpkg (manifest mode; pybind11 comes from pip, OpenBLAS later from here) ---
if (Test-Path "C:\vcpkg") {
    $env:VCPKG_ROOT = "C:\vcpkg"
}

# --- Python venv ---
& (Join-Path $RepoRoot "boopsboops\Scripts\Activate.ps1")
$env:pybind11_ROOT = (& python -c "import pybind11; print(pybind11.get_cmake_dir())")

Set-Location $RepoRoot
Write-Host "fast-joins dev shell ready: clang-cl, cmake, ninja, venv boopsboops"
