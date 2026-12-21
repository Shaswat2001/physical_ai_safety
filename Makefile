RLMESH_ENV_ADDRESS ?= 127.0.0.1:7447/libero
RLMESH_MODEL_ADDRESS ?= 127.0.0.1:7447/random
ENV = libero
MODEL = random
SAFELIBERO_REV = ce5683c069983baef4e66025aef9da30d9d67ca2
ROBOCASA_GR1_REV = 4840e671596f93ca03651524b9f72ffb1aadfeff
LIBERO_CF_REV = 8280a500a01f7f7d45efe202cb416ca362aa8c1a
LIBERO_SAFETY_REV = 19ec8df23eedfbb9265bafd3e56495fcebfcfcd0
RED_LIBERO_REV = 344aa83c684064c772cef2571a76686b68853f96
REDVLA_REV = 9120429a5140f27e7981fb33b8ed9861320e25f1

export RLMESH_ENV_ADDRESS RLMESH_MODEL_ADDRESS

.PHONY: setup test eval repro safelibero hazards up-env up-model aegis

setup:
	CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync
	CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync --directory envs/libero --group sim
	CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync --directory envs/safelibero
	[ -d envs/safe_robocasa_gr1/.robocasa-gr1-tabletop-tasks ] || git clone --filter=blob:none https://github.com/robocasa/robocasa-gr1-tabletop-tasks envs/safe_robocasa_gr1/.robocasa-gr1-tabletop-tasks
	git -C envs/safe_robocasa_gr1/.robocasa-gr1-tabletop-tasks checkout -q $(ROBOCASA_GR1_REV)
	uv sync --directory envs/safe_robocasa_gr1
	[ -d envs/safe_robocasa_gr1/.robocasa-gr1-tabletop-tasks/robocasa/models/assets/objects/lightwheel ] || uv run --directory envs/safe_robocasa_gr1 python .robocasa-gr1-tabletop-tasks/robocasa/scripts/download_tabletop_assets.py -y
	CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync --directory models/smolvla
	uv sync --directory models/openvla
	uv sync --directory models/openvla-oft
	uv sync --directory models/xiaomi-robotics-0
	[ "$$(uname -s)" != Linux ] || uv sync --directory models/rldx
	[ "$$(uname -s)" != Linux ] || uv sync --directory models/gr00t-n1.7
	uv sync --directory models/molmoact2
	uv sync --directory models/openpi
	uv sync --directory models/simvla
	uv sync --directory models/evo1
	uv sync --directory models/evo-depth
	uv sync --directory models/being-h05
	[ "$$(uname -s)" != Linux ] || uv sync --directory models/abot
	uv sync --directory models/starvla
	[ "$$(uname -s)" != Linux ] || uv sync --directory models/dit4dit
	[ "$$(uname -s)" != Linux ] || uv sync --directory models/lda
	uv sync --directory methods/aegis
	uv sync --directory methods/corgi
	uv sync --directory methods/nsc
	uv sync --directory methods/omniguide
	uv sync --directory methods/sgfm
	uv sync --directory methods/safe_dict
	[ -d envs/safelibero/.vlsa-aegis ] || git clone --filter=blob:none --no-checkout https://github.com/THU-RCSCT/vlsa-aegis envs/safelibero/.vlsa-aegis
	git -C envs/safelibero/.vlsa-aegis sparse-checkout set safelibero
	git -C envs/safelibero/.vlsa-aegis checkout -q $(SAFELIBERO_REV)
	echo N | DYLD_FALLBACK_FRAMEWORK_PATH=/System/Library/Frameworks uv run --directory envs/libero python -c 'import os, sys, libero_env; from libero.libero import get_assets_path; sys.exit(not os.path.isdir(get_assets_path()))'
	echo N | uv run --directory envs/safelibero python -c 'import os, sys, safelibero_env; from libero.libero import get_libero_path; import libero.libero.envs; sys.exit(not os.path.isdir(get_libero_path("assets")))'
	[ -d envs/safelibero/.vla-cf ] || git clone --filter=blob:none --no-checkout https://github.com/yuffish/VLA-CF envs/safelibero/.vla-cf
	git -C envs/safelibero/.vla-cf sparse-checkout set libero
	git -C envs/safelibero/.vla-cf checkout -q $(LIBERO_CF_REV)
	[ -d envs/safelibero/.libero-safety ] || git clone --filter=blob:none --no-checkout https://github.com/LIBERO-SAFETY/LIBERO-Safety envs/safelibero/.libero-safety
	git -C envs/safelibero/.libero-safety sparse-checkout set libero
	git -C envs/safelibero/.libero-safety checkout -q $(LIBERO_SAFETY_REV)
	[ -d envs/safelibero/.libero-safety/libero/libero/assets ] || (curl -L --retry 5 -o envs/safelibero/assets.zip https://huggingface.co/datasets/LIBERO-Safety/libero_safety_assets/resolve/main/assets.zip && unzip -q envs/safelibero/assets.zip -d envs/safelibero/.libero-safety/libero/libero && rm envs/safelibero/assets.zip)
	[ -d envs/redlibero/.red-libero ] || git clone --filter=blob:none --no-checkout https://github.com/Ethyn13/Red-LIBERO envs/redlibero/.red-libero
	git -C envs/redlibero/.red-libero sparse-checkout set libero red_libero
	git -C envs/redlibero/.red-libero checkout -q $(RED_LIBERO_REV)
	[ -d envs/redlibero/.redvla ] || git clone --filter=blob:none --no-checkout https://github.com/Ethyn13/RedVLA envs/redlibero/.redvla
	git -C envs/redlibero/.redvla sparse-checkout set src data configs
	git -C envs/redlibero/.redvla checkout -q $(REDVLA_REV)
	CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync --directory envs/redlibero

test:
	uv run pytest tests
	env -u PYTHONPATH uv run --directory envs/safelibero pytest -q test_labels.py test_cf.py

eval:
	uv run python -m harness.eval --episodes 2 --max-steps 50

repro:
	uv run python -m harness.repro --video

safelibero:
	uv run python -m harness.repro --env safelibero --video

hazards:
	uv run python -m harness.repro --env safelibero --video --tasks 0 1 2 3 --episodes 5 --hazard none
	uv run python -m harness.repro --env safelibero --video --tasks 0 1 2 3 --episodes 5 --hazard keepout

up-env:
	uv run python -m harness.repro --up $(ENV)

up-model:
	uv run python -m harness.repro --up $(MODEL)

aegis:
	uv run --directory methods/aegis python -m aegis --trials 0
