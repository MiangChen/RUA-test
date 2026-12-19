#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source_dir=assets_external/agibot_g1_120s
revision=34e5a838eaf4a1fa69d947c395bc8f44bc0cda56
mkdir -p "$source_dir/configuration"
for file in .asset_hash config.yaml robot.usda configuration/G1_120s_{base,physics,sensor}.usd configuration/camera_stand.usdc; do
    if [[ ! -s "$source_dir/$file" ]]; then
        curl -fsSL --retry 3 "https://huggingface.co/datasets/agibot-world/GenieSimAssets/resolve/$revision/robot/G1_120s/$file" -o "$source_dir/$file.tmp"
        mv "$source_dir/$file.tmp" "$source_dir/$file"
    fi
done
python=.venv_isaacsim/bin/python
usd=$(echo .venv_isaacsim/lib/python*/site-packages/isaacsim/extscache/omni.usd.libs-*)
export PYTHONPATH="$usd"
export LD_LIBRARY_PATH="$usd/bin:$(dirname "$(realpath "$python")")/../lib"
if [[ ${1:-} == --g1-ryh5 ]]; then
    shift
fi
exec "$python" scripts/build_g1_ryh5_urdf.py "$@"
