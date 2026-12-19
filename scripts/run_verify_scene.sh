#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_python="$repo_root/.venv_isaacsim/bin/python"
converter_lib="$(find "$repo_root/.venv_isaacsim/lib/python3.11/site-packages/isaacsim/extscache" -path '*/asset_converter_native_bindings/libs/libxml2.so.16' -print -quit)"

if [[ -n "$converter_lib" ]]; then
    mkdir -p "$repo_root/runtime_libs"
    ln -sf "$converter_lib" "$repo_root/runtime_libs/libxml2.so.2"
fi

export OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH="$repo_root/runtime_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$venv_python" "$repo_root/scripts/verify_scene.py" "$@"
