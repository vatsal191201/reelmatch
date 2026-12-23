#!/usr/bin/env bash
# Installs what ReelMatch needs on macOS or Linux, then runs a test render. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
say() { printf '\n==> %s\n' "$1"; }
stop() { printf '\nSETUP STOPPED: %s\n' "$1" >&2; exit 2; }

have_ffmpeg() {
  command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null
}

say "Checking ffmpeg"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"
if have_ffmpeg; then
  echo "Already installed."
elif [ "$(uname -s)" = Darwin ]; then
  command -v brew >/dev/null || stop "Homebrew is missing. Install it from https://brew.sh (it asks for your Mac password), then run setup again."
  brew install ffmpeg
else
  if [ "$(id -u)" = 0 ]; then root=""; elif sudo -n true 2>/dev/null; then root="sudo -n"; else root="none"; fi
  if command -v apt-get >/dev/null; then get="apt-get install -y ffmpeg"
  elif command -v dnf >/dev/null; then get="dnf install -y ffmpeg-free"
  elif command -v pacman >/dev/null; then get="pacman -S --noconfirm ffmpeg"
  else stop "Install ffmpeg with your system's package manager, then run setup again."; fi
  [ "$root" = none ] && stop "ffmpeg needs your password. In a terminal run:  sudo $get   then run setup again."
  if command -v apt-get >/dev/null; then $root apt-get update -qq; fi
  $root $get
fi
have_ffmpeg || stop "ffmpeg still cannot be found."

say "Checking uv (manages Python for this folder)"
if command -v uv >/dev/null; then
  echo "Already installed."
elif command -v brew >/dev/null; then
  brew install uv
else
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=0 sh
fi
command -v uv >/dev/null || stop "uv was installed but cannot be found. Open a new terminal and run setup again."

say "Installing the Python parts (first time takes a few minutes)"
uv sync --frozen

say "Picture models (260 MB, first time only) and a test render"
uv run --frozen tools/doctor.py
