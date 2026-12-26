"""Let the learner play on Metal through the CPU interface that the frozen collectors use.

Metal is quick at the network but slow to start and to read back. So the inputs are prepared on
the CPU, boards are padded to a few sizes, and one read-back brings the value and the first slot.
"""

from __future__ import annotations

import copy

import torch
from torch.nn.functional import pad

from selfplay.fast_policy import prepare

BLOCK = 32  # Metal prepares its programs again for every new batch size


class _Encoded:
    def __init__(self, enc, count, value, first):
        self.enc, self.count, self.value, self.first = enc, count, value, first
        self.context = self  # the collectors only pass this on to `value_from_context`


class MetalPlayer:
    """Wraps a `FastPolicy` on Metal; call `freeze_tables` on that policy before playing."""

    def __init__(self, model):
        self.model = model
        # `prepare` reads fixed tables only, so this copy never goes stale.
        self.base = copy.deepcopy(model.base).to("cpu").requires_grad_(False)

    def encode_board(self, obs):
        return self.encode(prepare(self.base, obs))

    def encode(self, x):
        count = len(x["ids"])
        # Padding goes on the first dimension; `pad` lists the dimensions from the last one.
        x = {k: pad(v, (0, 0) * (v.ndim - 1) + (0, -count % BLOCK)) for k, v in x.items()}
        enc = self.model.encode({k: v.to("mps") for k, v in x.items()})
        value, first = self.model.value_from_context(enc.context)[0], self.model.slot0_logits(enc)
        both = torch.cat((value.view(-1, 1), first), 1).cpu()[:count]
        return _Encoded(enc, count, both[:, 0], both[:, 1:])

    def value_from_context(self, encoded):
        return encoded.value, None

    def slot0_logits(self, encoded):
        return encoded.first

    def slot1_logits(self, encoded, first):
        first = pad(first, (0, -encoded.count % BLOCK)).to("mps")
        return self.model.slot1_logits(encoded.enc, first).cpu()[: encoded.count]

    def preview_logits(self, encoded):
        return self.model.preview_logits(encoded.enc).cpu()[: encoded.count]
