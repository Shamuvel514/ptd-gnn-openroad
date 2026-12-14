"""Training pipeline for PTDUnifiedModel (Physical, Timing & PA/RC DRC Prediction)."""

import argparse
from pathlib import Path
from typing import Dict, List
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import ModelConfig, TrainConfig
from .losses import JointPTDLoss
from .models import PTDUnifiedModel


def compute_binary_f1(preds: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> float:
    p = (preds >= thresh).float()
    t = (targets > 0.5).float()
    tp = float((p * t).sum())
    fp = float((p * (1.0 - t)).sum())
    fn = float(((1.0 - p) * t).sum())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def train_epoch(
    model: PTDUnifiedModel,
    dataset: List[Dict[str, torch.Tensor]],
    criterion: JointPTDLoss,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    for sample in dataset:
        batch = {k: v.to(device) for k, v in sample.items()}
        optimizer.zero_grad()
        outputs = model(
            batch["node_x"],
            batch["edge_index"],
            batch["edge_attr"],
            batch["pa_grid"],
            batch["rc_grid"],
            batch["node_gcell"],
            fanout_pairs=batch.get("fanout_pairs"),
        )
        losses = criterion(outputs, batch)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())
    n = max(1, len(dataset))
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def evaluate_epoch(
    model: PTDUnifiedModel,
    dataset: List[Dict[str, torch.Tensor]],
    criterion: JointPTDLoss,
    device: str,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    pa_f1_sum = 0.0
    rc_f1_sum = 0.0
    size_acc_sum = 0.0

    for sample in dataset:
        batch = {k: v.to(device) for k, v in sample.items()}
        outputs = model(
            batch["node_x"],
            batch["edge_index"],
            batch["edge_attr"],
            batch["pa_grid"],
            batch["rc_grid"],
            batch["node_gcell"],
            fanout_pairs=batch.get("fanout_pairs"),
        )
        losses = criterion(outputs, batch)
        loss_sum += float(losses["total"].item())
        pa_f1_sum += compute_binary_f1(outputs["pa_probs"], batch["drc_labels"])
        rc_f1_sum += compute_binary_f1(outputs["rc_probs"], batch["drc_labels"])
        size_acc_sum += float((outputs["size_probs"].argmax(dim=-1) == batch["size_labels"]).float().mean().item())

    n = max(1, len(dataset))
    return {
        "val_loss": loss_sum / n,
        "pa_f1": pa_f1_sum / n,
        "rc_f1": rc_f1_sum / n,
        "size_acc": size_acc_sum / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PTDUnifiedModel")
    parser.add_argument("--data-dir", required=True, help="Directory containing .pt placement graph samples")
    parser.add_argument("--out-ckpt", default="weights/ptd_gnn_best.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    m_cfg = ModelConfig()
    t_cfg = TrainConfig(epochs=args.epochs, device=args.device)

    files = sorted(Path(args.data_dir).glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt dataset files found in {args.data_dir}")
    samples = [torch.load(f, map_location="cpu") for f in files]
    split = max(1, int(0.9 * len(samples)))
    train_set, val_set = samples[:split], samples[split:] or samples[:1]

    model = PTDUnifiedModel(m_cfg).to(t_cfg.device)
    criterion = JointPTDLoss(
        area_lambda=t_cfg.area_reg_weight,
        timing_weight=t_cfg.timing_loss_weight,
        drc_weight=t_cfg.drc_loss_weight,
        gce_q=m_cfg.gce_q,
    ).to(t_cfg.device)
    optimizer = AdamW(model.parameters(), lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=t_cfg.epochs)

    best_val = float("inf")
    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, t_cfg.epochs + 1):
        tr = train_epoch(model, train_set, criterion, optimizer, t_cfg.device)
        va = evaluate_epoch(model, val_set, criterion, t_cfg.device)
        scheduler.step()
        if va["val_loss"] < best_val:
            best_val = va["val_loss"]
            torch.save(model.state_dict(), args.out_ckpt)
        if ep % 10 == 0 or ep == 1:
            print(
                f"Epoch {ep:03d} | train_loss={tr['total']:.4f} | val_loss={va['val_loss']:.4f} "
                f"| PA_F1={va['pa_f1']:.3f} | RC_F1={va['rc_f1']:.3f} | size_acc={va['size_acc']:.3f}"
            )


if __name__ == "__main__":
    main()
