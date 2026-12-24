import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

from anatomy import token_map

def test_token_map_covers_prefix_once_with_equal_cameras():
    ranges = token_map(141, [1] * 12, images=2)
    covered = sorted(i for start, end, _ in ranges for i in range(start, end))
    assert covered == list(range(141))
    sizes = {kind: end - start for start, end, kind in ranges}
    assert sizes["cam0"] == sizes["cam1"] == 64 and sizes["lang"] == 12 and sizes["state"] == 1

def test_state_reads_prefix_but_prefix_never_reads_state():
    # 4 image, 3 language (last one padding), 1 state: att marks state as its own block
    pad = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 1]], dtype=torch.bool)
    att = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.bool)
    mask = make_att_2d_masks(pad, att)[0].numpy()
    assert mask[7, :6].all() and mask[7, 7] and not mask[7, 6]
    assert not mask[:7, 7].any()
