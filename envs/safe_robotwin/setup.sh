#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROBOTWIN_REV=c3ddfa8b97d5519efa828b075999bd0006778e5e
ASSETS_REV=9dc9299c163db059931898a9f0852098a61155a1
CUROBO_REV=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH

[ -d .robotwin ] || git clone -q https://github.com/RoboTwin-Platform/RoboTwin .robotwin
git -C .robotwin checkout -q $ROBOTWIN_REV
uv sync
uv pip install --python .venv/bin/python setuptools==69.5.1 wheel ninja pip
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$(uv run --no-sync python -c 'import sapien, os; print(os.path.dirname(sapien.__file__))')/wrapper/urdf_loader.py"
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$(uv run --no-sync python -c 'import mplib, os; print(os.path.dirname(mplib.__file__))')/planner.py"
[ -d .curobo ] || git clone -q https://github.com/NVlabs/curobo.git .curobo
git -C .curobo checkout -q $CUROBO_REV
TORCH_CUDA_ARCH_LIST="$(uv run --no-sync python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')" FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-4} \
  uv pip install --python .venv/bin/python --no-build-isolation -e .curobo
uv pip install --python .venv/bin/python warp-lang==1.12.0 setuptools==69.5.1

mkdir -p .robotwin/assets
for name in embodiments objects background_texture; do
  [ -d .robotwin/assets/$name ] && continue
  uvx --from 'huggingface_hub[hf_transfer]==0.25.0' huggingface-cli download TianxingChen/RoboTwin2.0 --repo-type dataset --revision $ASSETS_REV --include $name.zip --local-dir .robotwin/assets
  unzip -q -o .robotwin/assets/$name.zip -d .robotwin/assets && rm -f .robotwin/assets/$name.zip
done
root=$(cd .robotwin && pwd)
for tmp in $(find .robotwin/assets/embodiments -name '*_tmp.yml'); do
  sed -e "s|\${ASSETS_PATH}|$root|g" -e "s|\$ASSETS_PATH|$root|g" "$tmp" > "${tmp%_tmp.yml}.yml"
done
SAPIEN_DISABLE_RAY_TRACING=1 uv run --no-sync python -c "import os, sys; sys.path.insert(0, '$root'); os.chdir('$root'); import envs; print('robotwin ok')"
