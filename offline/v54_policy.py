"""Offline inference for the fitted V5.4 ensemble. Only accepts the acting seat's view."""

import torch
from offline.v54_experiment import FIT, Scorer, features, identity


class V54Policy:
    def __init__(self, model, arm="joint"):
        state = torch.load(FIT, weights_only=True)
        if state["identity"] != identity():
            raise ValueError("Incompatible fit")
        self.model = model
        self.erase = arm == "erased"
        self.members = []
        for saved in state["states"][arm]:
            net = Scorer(state["width"], joint=arm != "additive")
            net.load_state_dict(saved)
            self.members.append(net.eval())

    @torch.no_grad()
    def choose(self, obs, actions):
        """Choose from four prevalidated legal options per observation, in V5.3 proposal order."""
        x = features(self.model, obs, actions, erase_order=self.erase)
        scores = torch.stack([net(x) for net in self.members])
        scores = (scores - scores.mean(-1, keepdim=True)).mean(0)
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid joint scores")
        index = scores.argmax(1)
        return actions[torch.arange(len(index)), index], index
