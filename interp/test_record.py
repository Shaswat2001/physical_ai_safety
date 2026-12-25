import numpy as np
import torch

from record import Artifacts, capture, load

def test_truth_aligns_predict_rows_to_their_env_step(tmp_path):
    artifacts = Artifacts(tmp_path)
    for episode, (length, predict_steps) in enumerate([(23, [0, 10, 20]), (7, [0])]):
        artifacts.start(episode, seed=episode)
        artifacts.arrays("steps", robot0_eef_pos=np.arange(length * 3, dtype=float).reshape(length, 3) + 100 * episode)
        artifacts.arrays("predicts", env_step=np.array(predict_steps), noise=np.zeros((len(predict_steps), 50, 32)))
        artifacts.finish(success=False, steps=length, instruction="x", device="cpu")
    ds = load(tmp_path)
    assert ds.index.tolist() == [[0, 0], [0, 10], [0, 20], [1, 0]]
    assert ds.truth("robot0_eef_pos").tolist() == [[0, 1, 2], [30, 31, 32], [60, 61, 62], [100, 101, 102]]

def test_capture_keeps_float16_cpu_copies_and_removes_hooks():
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    with capture({"first": net[0]}) as kept, capture({"second_in": net[1]}, inputs=True) as kept_in:
        for _ in range(3):
            net(torch.ones(1, 4))
    assert len(kept) == 3 and all(a.dtype == np.float16 and a.shape == (1, 4) for _, a in kept)
    assert np.array_equal(kept[0][1], kept_in[0][1])  # layer 0's output is layer 1's input
    assert not net[0]._forward_hooks and not net[1]._forward_hooks
