"""Objectives [B.1-B.4, C.5]: L = L_context + 1.0 L_cell + 0.05 L_usage."""
import math

import torch
import torch.nn.functional as F

T_STUDENT = 0.1
T_TEACHER = (0.04, 0.07)        # scheduled over the warmup steps [C.5]
CENTER_MOMENTUM = 0.9
W_CELL, W_USAGE = 1.0, 0.05


def teacher_temperature(step: int, warmup: int = 20_000, final: float = T_TEACHER[1]) -> float:
    """Linear 0.04 -> 0.07 over `warmup` steps (UNSPECIFIED shape; linear as in DINO), then constant.
    `final` (sweep only) replaces the end value; final <= 0.04 gives a constant `final`."""
    a, b = min(T_TEACHER[0], final), final
    return b if step >= warmup else a + (b - a) * step / warmup


class ContextLoss(torch.nn.Module):
    """DINO cross-entropy between the centred, sharpened teacher distribution (global view) and both student views."""

    def __init__(self, k: int):
        super().__init__()
        self.register_buffer('center', torch.zeros(1, k))

    def forward(self, student_logits: list, teacher_logits: torch.Tensor, t_teacher: float):
        q = F.softmax((teacher_logits - self.center) / t_teacher, dim=-1).detach()       # (1)
        loss = 0.0
        for a in student_logits:                                                          # v in {local, global}
            loss = loss - (q * F.log_softmax(a / T_STUDENT, dim=-1)).sum(-1).mean()      # (2)-(3)
        self.update_center(teacher_logits)
        return loss / len(student_logits)

    @torch.no_grad()
    def update_center(self, teacher_logits):
        # local-rank statistics, as in the archived distributed runs [B.2]
        self.center.mul_(CENTER_MOMENTUM).add_(teacher_logits.detach().mean(0, keepdim=True), alpha=1 - CENTER_MOMENTUM)


def usage_loss(student_logits: list) -> torch.Tensor:
    """Negative entropy of the batch-mean prototype distribution from UNTEMPERED student logits (4)-(5)."""
    tot = 0.0
    for a in student_logits:
        r = F.softmax(a.float(), dim=-1).mean(0).clamp_min(1e-8)
        tot = tot + (r * r.log()).sum()
    return tot / len(student_logits)                                                      # 1/2 sum_v


def cell_loss(pred: torch.Tensor, target: torch.Tensor, measured: torch.Tensor) -> torch.Tensor:
    """(6): squared error over all originally measured entries (hidden and visible), divided by their batch count."""
    m = measured.float()
    return ((pred.float() - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)


def ema_momentum(step: int, total: int, base: float = 0.996) -> float:
    """Teacher momentum 0.996 -> 1.0 (cosine, as in DINO; UNSPECIFIED shape)."""
    return 1 - (1 - base) * (math.cos(math.pi * min(step, total) / total) + 1) / 2
