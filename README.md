# physical_ai_safety

## Setup and commands

Needs [uv](https://docs.astral.sh/uv/), make and CMake (`brew install cmake`; hf-egl-probe builds from source). uv installs the Python each project asks for.

```sh
make setup                  # uv sync of the root, envs, every models/* (rldx, gr00t-n1.7, abot on Linux only), methods/aegis
make test                   # root tests + SafeLIBERO label tests
make up-env ENV=libero      # serve an env on 127.0.0.1:7447 (libero, safelibero)
make up-model MODEL=random  # serve a model on 127.0.0.1:7447 (random, smolvla, openvla, openvla-oft, xiaomi-robotics-0, rldx, gr00t-n1.7, molmoact2, openpi, simvla, evo1, evo-depth, being-h05, abot, starvla)
make eval                   # 2 episodes x 50 steps against the served env and model
make repro                  # SmolVLA on LIBERO-10, starts its own servers
make safelibero             # SmolVLA on SafeLIBERO Long
make hazards                # SafeLIBERO baseline, hazard none and keepout
make aegis                  # AEGIS: safety assessment (VLM, GroundingDINO, fused points, obstacle ellipsoid)
```
