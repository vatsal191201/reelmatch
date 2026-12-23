# Installs what ReelMatch needs on Windows, then runs a test render. Safe to run again.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Say($words) { Write-Host "`n==> $words" }
function Stop-Setup($words) { Write-Host "`nSETUP STOPPED: $words"; exit 2 }
function Update-Path {
    # Installers change PATH for new windows only; read it again for this one.
    $env:Path = @([Environment]::GetEnvironmentVariable("Path", "Machine"), [Environment]::GetEnvironmentVariable("Path", "User"),
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links", "$env:USERPROFILE\.local\bin", $env:Path) -join ";"
}
function Have($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Install-Package($id) {
    if (-not (Have winget)) { Stop-Setup "winget is missing. Install 'App Installer' from the Microsoft Store, then run setup again." }
    winget install --id $id --exact --source winget --accept-source-agreements --accept-package-agreements --disable-interactivity
    Update-Path
}

Update-Path
Say "Checking ffmpeg"
if ((Have ffmpeg) -and (Have ffprobe)) { Write-Host "Already installed." } else { Install-Package "Gyan.FFmpeg" }
if (-not ((Have ffmpeg) -and (Have ffprobe))) { Stop-Setup "ffmpeg was installed but cannot be found. Open a new window and run setup again." }

Say "Checking uv (manages Python for this folder)"
if (Have uv) { Write-Host "Already installed." } else { Install-Package "astral-sh.uv" }
if (-not (Have uv)) { Stop-Setup "uv was installed but cannot be found. Open a new window and run setup again." }

Say "Installing the Python parts (first time takes a few minutes)"
uv sync --frozen
if ($LASTEXITCODE -ne 0) { Stop-Setup "The Python parts did not install. The messages above say why." }

Say "Picture models (260 MB, first time only) and a test render"
uv run --frozen tools/doctor.py
exit $LASTEXITCODE
