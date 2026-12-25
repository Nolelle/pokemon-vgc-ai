"""Keep a model's weights, gradients and AdamW memory each in one block of memory.

As about 150 separate tensors, gathering the gradients and stepping took 15 ms of a 66 ms
learning step. On whole blocks the same fused AdamW arithmetic takes about 3 ms. Checkpoints keep
PyTorch's own layout, so either form can resume from the other.
"""

from __future__ import annotations

import torch


class Flat:
    """Wrap `opt`, which must hold all of `model`'s parameters in order."""

    def __init__(self, model, opt):
        params = list(model.parameters())
        grouped = [p for g in opt.param_groups for p in g["params"]]
        if [id(p) for p in params] != [id(p) for p in grouped]:
            raise ValueError("The optimizer's parameters are not in the model's order")
        self.opt, self._params = opt, params
        self._sizes = [p.numel() for p in params]
        self.params = self._block([p.detach() for p in params])
        self.grads = torch.zeros_like(self.params)
        self._adam = isinstance(opt, torch.optim.AdamW)
        if self._adam:
            if any(g["amsgrad"] or g["maximize"] for g in opt.param_groups):
                raise ValueError("Unsupported AdamW setting")
            old = [opt.state.get(p, {}) for p in params]
            steps = {float(s["step"]) if s else 0.0 for s in old}
            if len(steps) != 1:
                raise ValueError("Parameters have taken different numbers of steps")
            self._step = torch.tensor(steps.pop(), device=self.params.device)
            self._memory = [
                self._block([s[k] if s else torch.zeros_like(p) for s, p in zip(old, params)])
                for k in ("exp_avg", "exp_avg_sq")
            ]
            for p, avg, sq in zip(params, *map(self._views, self._memory), strict=True):
                opt.state[p] = dict(step=self._step, exp_avg=avg, exp_avg_sq=sq)
        for p, value, grad in zip(
            params, self._views(self.params), self._views(self.grads), strict=True
        ):
            p.data, p.grad = value, grad

    @staticmethod
    def _block(tensors):
        return torch.cat([t.reshape(-1) for t in tensors])

    def _views(self, block):
        parts = block.split(self._sizes)
        return [x.view_as(p) for x, p in zip(parts, self._params, strict=True)]

    def step(self) -> None:
        if not self._adam:
            self.opt.step()
            return
        self._step += 1
        start = 0
        for g in self.opt.param_groups:
            end = start + sum(p.numel() for p in g["params"])
            weights, grads, avg, sq = (
                [x[start:end]] for x in (self.params, self.grads, *self._memory)
            )
            torch._fused_adamw_(
                weights,
                grads,
                avg,
                sq,
                [],
                [self._step],
                lr=g["lr"],
                beta1=g["betas"][0],
                beta2=g["betas"][1],
                weight_decay=g["weight_decay"],
                eps=g["eps"],
                amsgrad=False,
                maximize=False,
            )
            start = end

    def state_dict(self) -> dict:
        return self.opt.state_dict()
