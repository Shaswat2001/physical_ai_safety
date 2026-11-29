import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SERVED = {
    "chunky": "spike_helpers:ChunkModel",
    "chunky-whole": "spike_helpers:WholeChunkModel",
    "noisy": "spike_helpers:NoisyModel",
}


def start(name, target, address, ready):
    env = {**os.environ, "RLMESH_ADDRESS": address, "RLMESH_NAME": name, "RLMESH_READY_FILE": str(ready)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "rlmesh.serve", target],
        cwd=HERE,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while not ready.exists():
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError(f"{target} did not start serving")
        time.sleep(0.05)
    return proc


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"127.0.0.1:{port}"
    tmp = tmp_path_factory.mktemp("served")
    procs = []
    try:
        for name, target in SERVED.items():
            procs.append(start(name, target, address, tmp / f"{name}.ready"))
        yield address
    finally:
        for proc in reversed(procs):
            proc.kill()
        for proc in procs:
            proc.wait(timeout=10)
