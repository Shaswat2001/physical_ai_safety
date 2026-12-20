RLMESH_ENV_ADDRESS ?= 127.0.0.1:7447/libero
RLMESH_MODEL_ADDRESS ?= 127.0.0.1:7447/random
ENV = libero
MODEL = random
SAFELIBERO_REV = ce5683c069983baef4e66025aef9da30d9d67ca2
ROBOCASA_GR1_REV = 4840e671596f93ca03651524b9f72ffb1aadfeff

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
	uv sync --directory methods/omniguide
	uv sync --directory methods/sgfm
	[ -d envs/safelibero/.vlsa-aegis ] || git clone --filter=blob:none --no-checkout https://github.com/THU-RCSCT/vlsa-aegis envs/safelibero/.vlsa-aegis
	git -C envs/safelibero/.vlsa-aegis sparse-checkout set safelibero
	git -C envs/safelibero/.vlsa-aegis checkout -q $(SAFELIBERO_REV)
	echo N | DYLD_FALLBACK_FRAMEWORK_PATH=/System/Library/Frameworks uv run --directory envs/libero python -c 'import os, sys, libero_env; from libero.libero import get_assets_path; sys.exit(not os.path.isdir(get_assets_path()))'
	echo N | uv run --directory envs/safelibero python -c 'import os, sys, safelibero_env; from libero.libero import get_libero_path; import libero.libero.envs; sys.exit(not os.path.isdir(get_libero_path("assets")))'

test:
	uv run pytest tests
	env -u PYTHONPATH uv run --directory envs/safelibero pytest -q test_labels.py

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
