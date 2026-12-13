import torch

from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX


def action_tokens(token_ids):
    return token_ids > ACTION_TOKEN_BEGIN_IDX


def get_current_action_mask(token_ids):
    cumsum = torch.cumsum(token_ids != IGNORE_INDEX, dim=1)
    return action_tokens(token_ids) * ((1 <= cumsum) & (cumsum <= ACTION_DIM))


def get_next_actions_mask(token_ids):
    cumsum = torch.cumsum(token_ids != IGNORE_INDEX, dim=1)
    return action_tokens(token_ids) * (cumsum > ACTION_DIM)
