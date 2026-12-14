"""The direct policy must never request hidden-world reconstruction."""

import torch
from offline.check_v4_information_aliases import OWN_TEAM, FOE_TEAM, leads
from offline.v5_decide import decide
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.rust_search import RustWorldRoot, _factored_mask_for_battle
from vgc.rl.v5_campaign import CampaignPolicy


def test_public_optional_search():
    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = CampaignPolicy(RustFactoredPolicy(width=64, layers=1), "v5").eval()
    battle = leads(OWN_TEAM, FOE_TEAM)
    history = ContextOrder()
    history.observe(battle.log("p1"))
    x = battle.encode_rich(0)
    obs = history.encode(x, 0)
    args = (model, obs, *_factored_mask_for_battle(battle, 0, battle.space, x), battle.space)
    calls = []

    def worlds():
        calls.append(1)
        yield RustWorldRoot(battle, 0, 1, [None] * 6, [None] * 6, [[] for _ in range(6)]), 1.0

    legal = {str(x) for x in battle.legal_choices(0)}
    before = battle.log("p1")
    assert decide(*args, public_worlds=worlds) in legal
    assert not calls
    assert decide(*args, search=True, public_worlds=worlds, width=2, repeats=2) in legal
    assert calls == [1] and battle.log("p1") == before
