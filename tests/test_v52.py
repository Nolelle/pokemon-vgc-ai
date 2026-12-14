"""Paired counterfactual evidence and runtime choice boundaries."""

import torch

from offline.arena_v52 import rerank
from offline.v52_audit import summarize


def test_only_legal_close_moves_with_evidence_can_change():
    logits = torch.zeros(6, 47)
    logits[:, 0] = 3
    logits[:, 1] = 2.75
    logits[:, 2] = 9
    logits[2, 40] = 3.1
    logits[3, 1] = 1
    legal = torch.ones_like(logits, dtype=torch.bool)
    legal[:, 2] = False
    legal[4, 1:] = False
    gains = torch.zeros_like(logits)
    gains[:, 1] = 1
    gains[5, 1] = 0
    seen = torch.tensor([True, False, True, True, True, True])
    adjusted, eligible, change = rerank(logits, legal, gains, seen)
    assert eligible.tolist() == [True, False, False, False, False, True]
    assert change.tolist() == [True, False, False, False, False, False]
    expected = logits.clone()
    expected[0, :2] = expected[0, :2].flip(0)
    torch.testing.assert_close(adjusted, expected)
    torch.testing.assert_close(
        adjusted.masked_fill(~legal, -torch.inf).logsumexp(1),
        logits.masked_fill(~legal, -torch.inf).logsumexp(1),
    )


def test_reversed_comparisons_vote_once_and_cancel():
    row = dict(batch=1, game=2, row=34)
    result = summarize(
        [dict(row, fits=[5101], scores=[[1, 0]]), dict(row, fits=[5102], scores=[[0, 1]])]
    )
    assert result["5101"]["gain"] == 1 and result["5102"]["gain"] == -1
    assert result["unique"]["n"] == 1 and result["unique"]["gain"] == 0
