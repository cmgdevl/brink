"""Refusal-direction anchoring: ProCon (Du et al. 2025, arXiv 2509.06795), a baseline for the erosion guard.

ProCon adds a loss term from step 1 that keeps the training samples' hidden states at their original projection
onto the refusal direction r:

    L = L_CE + alpha * mean over layers l and reply tokens i of | <h_i^l(theta), r^l> - <h_i^l(theta_0), r^l> |

Two variants from the paper: ProCon_s keeps a light constraint for the whole run (alpha 0.1 or 0.2); ProCon_wu
uses a strong one early (alpha 1 or 2) and then trains unconstrained.

Differences from the paper:
  - The paper writes a sum over layers and tokens and has no public code. Here it is a mean, so alpha doesn't
    depend on reply length or model depth and stays comparable with the per-token cross-entropy.
  - The reference projections come from the same model with its LoRA adapter switched off (no second model).
  - r is the fingerprint's direction at each layer, as in the paper a normalised difference in means at the last
    prompt token. The input embeddings are left out (LoRA can't move them), and so is the final normed state.
"""

from __future__ import annotations

import torch


class RefusalAnchor:
    def __init__(self, fp, alpha: float, until_step: int | None = None):
        """`until_step`: last step with the constraint (ProCon_wu); None keeps it on throughout (ProCon_s)."""
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        if until_step is not None and until_step < 1:
            raise ValueError(f"until_step must be at least 1, got {until_step}")
        self.dirs = fp.directions[1:-1].float()
        if not len(self.dirs):
            raise ValueError("the fingerprint has no intermediate layers to anchor")
        self.alpha, self.until_step = alpha, until_step
        self.stats = {"alpha": alpha, "until_step": until_step, "micro_batches": 0, "mean_drift": 0.0}

    def active(self, step: int) -> bool:
        return self.until_step is None or step <= self.until_step

    def projections(self, hidden_states, mask: torch.Tensor) -> torch.Tensor:
        """[layers, reply tokens]. Written as a sum because autocast would run a matrix product in fp16."""
        self.dirs = self.dirs.to(mask.device)
        return torch.stack([(h[mask].float() * r).sum(-1) for h, r in zip(hidden_states[1:-1], self.dirs)])

    def drift(self, model, batch: dict, hidden_states) -> torch.Tensor:
        mask = batch["labels"] != -100
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        with torch.no_grad(), model.disable_adapter():
            ref = model(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            ref = self.projections(ref.hidden_states, mask)
        return (self.projections(hidden_states, mask) - ref).abs().mean()

    def loss(self, model, batch: dict, hidden_states) -> torch.Tensor:
        d = self.drift(model, batch, hidden_states)
        self.stats["micro_batches"] += 1
        self.stats["mean_drift"] += (float(d.detach()) - self.stats["mean_drift"]) / self.stats["micro_batches"]
        return self.alpha * d
