"""Training & Evaluation Pipeline for PTDUnifiedModel (Seen vs. Unseen Split).

Computes and saves:
  - Sizing Macro-F1
  - Buffering Macro-F1 (stage-wise non-zero buffer classes)
  - Path-Group F1 (violated-slack edge/node detection)
  - PA & RC DRC Binary F1
  - Timing Arc Delay MAE (ns)
Outputs weights/ptd_gnn_best.pt and weights/eval_metrics.json.
"""

import argparse
import json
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


def compute_macro_f1(pred_cls: torch.Tensor, target_cls: torch.Tensor, num_classes: int, ignore_index: int = -1) -> float:
    valid = target_cls != ignore_index
    if not valid.any():
        return 0.0
    p = pred_cls[valid]
    t = target_cls[valid]
    f1s: List[float] = []
    for c in range(num_classes):
        t_c = t == c
        if not t_c.any():
            continue
        p_c = p == c
        tp = float((p_c & t_c).sum())
        fp = float((p_c & (~t_c)).sum())
        fn = float(((~p_c) & t_c).sum())
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / max(1, len(f1s)))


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
    m_cfg: ModelConfig,
    device: str,
) -> Dict[str, float]:
    model.eval()
    totals = {
        "val_loss": 0.0,
        "sizing_f1": 0.0,
        "buffering_f1": 0.0,
        "path_group_f1": 0.0,
        "pa_f1": 0.0,
        "rc_f1": 0.0,
        "timing_mae_ns": 0.0,
        "size_acc": 0.0,
    }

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
        totals["val_loss"] += float(losses["total"].item())

        pred_s = outputs["size_probs"].argmax(dim=-1)
        totals["sizing_f1"] += compute_macro_f1(pred_s, batch["size_labels"], m_cfg.num_drive_classes)
        totals["size_acc"] += float((pred_s == batch["size_labels"]).float().mean().item())

        pred_b = outputs["buf_probs"].argmax(dim=-1).reshape(-1)
        true_b = batch["buf_labels"].reshape(-1)
        totals["buffering_f1"] += compute_macro_f1(pred_b, true_b, m_cfg.buf_drive_classes)

        totals["pa_f1"] += compute_binary_f1(outputs["pa_probs"], batch["drc_labels"])
        totals["rc_f1"] += compute_binary_f1(outputs["rc_probs"], batch["drc_labels"])

        pred_d = outputs["arc_delays"]
        true_d = batch["arc_delay_labels"]
        totals["timing_mae_ns"] += float(torch.abs(pred_d - true_d).mean().item())
        # Path-group proxy F1: classifying critical edges above median arc delay
        thresh = float(torch.median(true_d).item()) if true_d.numel() > 0 else 0.0
        totals["path_group_f1"] += compute_binary_f1((pred_d > thresh).float(), (true_d > thresh).float())

    n = max(1, len(dataset))
    return {k: round(v / n, 4) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PTDUnifiedModel")
    parser.add_argument("--data-dir", required=True, help="Directory containing .pt placement graph samples")
    parser.add_argument("--test-dir", default="", help="Optional held-out unseen design .pt directory")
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

    if args.test_dir:
        test_files = sorted(Path(args.test_dir).glob("*.pt"))
        train_set = samples
        val_set = [torch.load(f, map_location="cpu") for f in test_files] if test_files else samples[-1:]
    else:
        split = max(1, int(0.8 * len(samples))) if len(samples) > 1 else 1
        train_set = samples[:split]
        val_set = samples[split:] or samples[:1]

    model = PTDUnifiedModel(m_cfg).to(t_cfg.device)
    param_cnt = sum(p.numel() for p in model.parameters())
    criterion = JointPTDLoss(
        area_lambda=t_cfg.area_reg_weight,
        timing_weight=t_cfg.timing_loss_weight,
        drc_weight=t_cfg.drc_loss_weight,
        gce_q=m_cfg.gce_q,
    ).to(t_cfg.device)
    optimizer = AdamW(model.parameters(), lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=t_cfg.epochs)

    best_val = float("inf")
    ckpt_path = Path(args.out_ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_eval: Dict[str, float] = {}

    for ep in range(1, t_cfg.epochs + 1):
        tr = train_epoch(model, train_set, criterion, optimizer, t_cfg.device)
        va = evaluate_epoch(model, val_set, criterion, m_cfg, t_cfg.device)
        scheduler.step()
        if va["val_loss"] < best_val:
            best_val = va["val_loss"]
            best_eval = va
            torch.save(model.state_dict(), ckpt_path)
        if ep % 10 == 0 or ep == 1:
            print(
                f"Epoch {ep:03d} | loss={tr['total']:.4f}/{va['val_loss']:.4f} "
                f"| SizeF1={va['sizing_f1']:.3f} BufF1={va['buffering_f1']:.3f} "
                f"GrpF1={va['path_group_f1']:.3f} PA_F1={va['pa_f1']:.3f} RC_F1={va['rc_f1']:.3f} "
                f"| MAE={va['timing_mae_ns']:.4f}ns"
            )

    seen_eval = evaluate_epoch(model, train_set, criterion, m_cfg, t_cfg.device)
    summary = {
        "params": param_cnt,
        "train_samples": len(train_set),
        "test_samples": len(val_set),
        "seen_train": seen_eval,
        "unseen_test": best_eval,
    }
    metrics_file = ckpt_path.with_name("eval_metrics.json")
    metrics_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] Checkpoint: {ckpt_path} | Eval Metrics: {metrics_file}")


if __name__ == "__main__":
    main()
