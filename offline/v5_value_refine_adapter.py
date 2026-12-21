"""Bound the experimental value refinement to an offline inference block."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from offline.v5_value_refine import corrected_logits
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256
from selfplay.v5_teacher import digest


def load_refinement(path, checkpoint=CHECKPOINT):
    data = json.loads(Path(path).read_text())
    if data['checkpoint'] != LADDER_SHA256 or digest(checkpoint) != data['checkpoint']:
        raise ValueError('Refinement does not match frozen parent')
    return data['heads'][data['selected']]


@contextmanager
def refined_value(policy, head):
    """Replace only the value calculation for this offline search block."""
    frozen_value = policy.value_from_context

    def value(context):
        _, base_logit = frozen_value(context)
        logit = corrected_logits(context, base_logit, head)
        return 2*logit.sigmoid()-1, logit

    with patch.object(policy, 'value_from_context', value):
        yield policy
