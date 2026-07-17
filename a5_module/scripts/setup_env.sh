#!/usr/bin/env bash
set -euo pipefail
MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$MODULE_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3}"
VENV_DIR="${VENV_DIR:-.venv-a5}"
"$PYTHON_BOOTSTRAP" -m venv "$VENV_DIR"
if [[ -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "$VENV_DIR/bin/activate"
else
  # Native Windows Python creates Scripts/activate even when called from Git Bash.
  # shellcheck source=/dev/null
  source "$VENV_DIR/Scripts/activate"
fi
python -m pip install --upgrade pip wheel
python -m pip install -r a5_module/requirements.txt

mkdir -p a5_module/vendor a5_module/configs
JAR="a5_module/vendor/javatuples-1.2.jar"
if [[ ! -f "$JAR" ]]; then
  URL="https://repo.maven.apache.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar"
  if command -v curl >/dev/null 2>&1; then curl -L "$URL" -o "$JAR"
  elif command -v wget >/dev/null 2>&1; then wget -O "$JAR" "$URL"
  else echo "Install curl/wget or download $URL to $JAR" >&2; exit 1
  fi
fi
[[ -f a5_module/configs/models.env ]] || python a5_module/src/configure_models.py
[[ -f a5_module/configs/runtime.env ]] || cp a5_module/configs/runtime.env.example a5_module/configs/runtime.env
echo "Environment ready. Review a5_module/configs/models.env, then source $VENV_DIR/bin/activate."
