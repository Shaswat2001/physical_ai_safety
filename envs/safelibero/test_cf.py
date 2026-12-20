from libero_cf_env import instructed


def test_instructed_condition_follows_the_instruction_not_list_order():
    conditions = ["on cookies_1 plate_1", "on akita_black_bowl_1 plate_1", "on glazed_rim_porcelain_ramekin_1 plate_1"]
    assert instructed("pick up the ramekin and place it on the plate", conditions) == conditions[2]
    assert instructed("pick up the cookie box and place it on the plate", conditions) == conditions[0]
