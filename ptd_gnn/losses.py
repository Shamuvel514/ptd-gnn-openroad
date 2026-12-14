"""Multi-task loss functions for PTD-GNN-OpenROAD.

Combines:
1. Physical Classification Loss (Paper 1 Eq. 3) + Slack-Weighted Area Penalty
2. Timing Path Delay MSE Loss (Paper 1 Eq. 4)
3. Generalized Cross Entropy (GCE) Loss with q=0.3 for noisy shared DRC labels (Paper 2 Eqs. 1-3)
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SlackAreaAwareSizingLoss(nn.Module):
    """Cross-entropy for gate sizing/buffering plus slack-aware area regularization.

    Improves on Paper 1 Eq. (3) by penalizing large predicted drive strengths on
    cells with positive timing slack, preventing unnecessary area and congestion bloat.
    """

    def __init__(self, drive_area_weights: Optional[torch.Tensor] = None, area_lambda: float = 0.05):
        super().__init__()
        self.area_lambda = area_lambda
        if drive_area_weights is not None:
            self.register_buffer("drive_area_weights", drive_area_weights)
        else:
            # Normalized area factors for X0..X16 drive strengths
            self.register_buffer(
                "drive_area_weights",
                torch.tensor([0.5, 1.0, 1.5, 2.2, 3.0, 4.0, 5.5, 7.5], dtype=torch.float32),
            )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        slack_norm: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
    ) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, ignore_index=ignore_index)
        if slack_norm is None or self.area_lambda <= 0.0:
            return ce_loss

        probs = F.softmax(logits, dim=-1)
        weights = self.drive_area_weights[: logits.size(-1)].to(logits.device)
        expected_area = (probs * weights.unsqueeze(0)).sum(dim=-1)
        # Only penalize area on cells that already have positive slack margin
        pos_slack_gate = torch.clamp(slack_norm, min=0.0, max=1.0)
        area_reg = (pos_slack_gate * expected_area).mean()
        return ce_loss + self.area_lambda * area_reg


class TimingPathLoss(nn.Module):
    """Timing arc delay + accumulated path delay MSE loss (Paper 1 Eq. 4)."""

    def __init__(self, arc_weight: float = 0.3):
        super().__init__()
        self.arc_weight = arc_weight

    def forward(
        self,
        pred_arc_delays: torch.Tensor,
        true_arc_delays: torch.Tensor,
        pred_path_delays: Optional[torch.Tensor] = None,
        true_path_delays: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        arc_mse = F.mse_loss(pred_arc_delays, true_arc_delays)
        if pred_path_delays is not None and true_path_delays is not None:
            path_mse = F.mse_loss(pred_path_delays, true_path_delays)
            return path_mse + self.arc_weight * arc_mse
        return arc_mse


class GeneralizedCrossEntropyLoss(nn.Module):
    """Generalized Cross Entropy (GCE) loss for noisy shared DRC hotspot labels.

    Implements Paper 2 Eqs. (1)-(3):
        L_1 = sum_{y=1} (1 - p^q) / q
        L_0 = sum_{y=0} (1 - (1 - p)^q) / q
        L = (L_1 + L_0) / |y|
    where q in (0, 1], empirically set to q = 0.3 in Paper 2.
    """

    def __init__(self, q: float = 0.3, pos_weight: float = 2.0, eps: float = 1e-6):
        super().__init__()
        if not (0.0 < q <= 1.0):
            raise ValueError(f"GCE parameter q must be in (0, 1], got {q}")
        self.q = q
        self.pos_weight = pos_weight
        self.eps = eps

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(probs, min=self.eps, max=1.0 - self.eps)
        y1_mask = (targets > 0.5).float()
        y0_mask = 1.0 - y1_mask

        l1 = y1_mask * (1.0 - torch.pow(p, self.q)) / self.q
        l0 = y0_mask * (1.0 - torch.pow(1.0 - p, self.q)) / self.q

        # Weight positive (DRC hotspot) gcells slightly higher due to 2.19% class imbalance (Paper 2 Table 1)
        loss = (self.pos_weight * l1 + l0).mean()
        return loss


class JointPTDLoss(nn.Module):
    """Unified multi-objective loss for Physical, Timing, and PA/RC DRC prediction."""

    def __init__(
        self,
        drive_area_weights: Optional[torch.Tensor] = None,
        area_lambda: float = 0.05,
        timing_weight: float = 1.0,
        drc_weight: float = 0.5,
        gce_q: float = 0.3,
    ):
        super().__init__()
        self.sizing_loss = SlackAreaAwareSizingLoss(drive_area_weights, area_lambda)
        self.buf_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.timing_loss = TimingPathLoss()
        self.gce_loss = GeneralizedCrossEntropyLoss(q=gce_q)
        self.timing_weight = timing_weight
        self.drc_weight = drc_weight

    def forward(self, outputs: dict, batch: dict) -> dict:
        l_size = self.sizing_loss(
            outputs["size_logits"],
            batch["size_labels"],
            slack_norm=batch.get("slack_norm"),
        )

        # Buffer matrix stage loss (B_nets * max_fanouts * stages, classes)
        l_buf = self.buf_loss(
            outputs["buf_logits"].reshape(-1, outputs["buf_logits"].size(-1)),
            batch["buf_labels"].reshape(-1),
        )

        l_time = self.timing_loss(
            outputs["arc_delays"],
            batch["arc_delay_labels"],
            outputs.get("path_delays"),
            batch.get("path_delay_labels"),
        )

        l_pa = self.gce_loss(outputs["pa_probs"], batch["drc_labels"])
        l_rc = self.gce_loss(outputs["rc_probs"], batch["drc_labels"])

        total = l_size + l_buf + self.timing_weight * l_time + self.drc_weight * (l_pa + l_rc)
        return {
            "total": total,
            "sizing": l_size,
            "buffering": l_buf,
            "timing": l_time,
            "pa_drc": l_pa,
            "rc_drc": l_rc,
        }
