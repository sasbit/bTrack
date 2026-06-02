"""Train a merge-capable Trackastra model on synthetic data.

The released general_2d model uses ``causal_norm="quiet_softmax"``, which makes
candidate parents compete and drives the second-parent affinity to zero. Setting
``causal_norm="none"`` makes the output an elementwise sigmoid, so a child can
have high affinity to two parents, and the supervision comes from synthetic
movies whose association matrix contains merges.

The loss follows the upstream BCEWithLogits + division upweighting; weights are
warm-started from the pretrained general_2d checkpoint.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import lightning as pl
import torch
import yaml
from torch.utils.data import DataLoader, random_split

from trackastra.model import TrackingTransformer
from trackastra.utils import blockwise_sum

from .dataset import SyntheticMergeDataset, collate

PRETRAINED_DIR = Path(
    os.path.expanduser("~/Library/Application Support/trackastra/models/general_2d")
)
OUT_DIR = Path(__file__).resolve().parent / "model_merge"


class MergeLightningModule(pl.LightningModule):
    """Slim re-implementation of the upstream loss for causal_norm='none'."""

    def __init__(self, model: TrackingTransformer, lr: float = 1e-4, div_upweight: float = 20.0,
                 delta_cutoff: int = 2):
        super().__init__()
        self.model = model
        self.lr = lr
        self.div_upweight = div_upweight
        self.delta_cutoff = delta_cutoff
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction="none")

    def _common_step(self, batch, eps=torch.finfo(torch.float32).eps):
        feats = batch["features"]
        coords = batch["coords"]
        A = batch["assoc_matrix"]
        timepoints = batch["timepoints"]
        padding_mask = batch["padding_mask"].bool()

        A_pred = self.model(coords, feats, padding_mask=padding_mask)
        A_pred = A_pred.clamp(torch.finfo(torch.float16).min, torch.finfo(torch.float16).max)

        mask_invalid = torch.logical_or(padding_mask.unsqueeze(1), padding_mask.unsqueeze(2))
        A_pred = A_pred.masked_fill(mask_invalid, 0.0)
        loss = self.criterion(A_pred, A)

        with torch.no_grad():
            bs1 = torch.stack([blockwise_sum(a, t, dim=-1) for a, t in zip(A, timepoints)], 0)
            bs2 = torch.stack([blockwise_sum(a, t, dim=-2) for a, t in zip(A, timepoints)], 0)
            block_sum = A * (bs1 + bs2)
            normal_tracks = block_sum == 2
            division_tracks = block_sum > 2
            loss_weight = 1 + 1.0 * normal_tracks + self.div_upweight * division_tracks

        loss = loss * loss_weight
        dt = timepoints.unsqueeze(1) - timepoints.unsqueeze(2)
        mask_time = torch.logical_and(dt > 0, dt <= self.delta_cutoff)
        mask = (mask_time & ~mask_invalid).float()

        loss = (loss * mask).sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) + eps)
        return loss.mean()

    def training_step(self, batch, _):
        loss = self._common_step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        loss = self._common_step(batch)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-5)


def build_model(causal_norm: str = "none", warm_start: bool = True) -> TrackingTransformer:
    cfg = yaml.safe_load((PRETRAINED_DIR / "config.yaml").read_text())
    cfg["causal_norm"] = causal_norm
    model = TrackingTransformer(**cfg)
    if warm_start and (PRETRAINED_DIR / "model.pt").exists():
        state = torch.load(PRETRAINED_DIR / "model.pt", map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"warm-started from pretrained (missing={len(missing)}, unexpected={len(unexpected)})")
    return model


@torch.no_grad()
def second_parent_affinity(model: TrackingTransformer, samples: list[dict]) -> dict:
    """On windows with a merge, report the model's affinity to the 1st/2nd parent."""
    model.eval()
    first, second = [], []
    for s in samples:
        coords = s["coords"].unsqueeze(0)
        feats = s["features"].unsqueeze(0)
        pad = torch.zeros(1, coords.shape[1], dtype=torch.bool)
        logits = model(coords, feats, padding_mask=pad)
        P = torch.sigmoid(logits)[0]
        A_gt = s["assoc_matrix"].numpy()
        tps = s["timepoints"].numpy()
        n = len(tps)
        for j in range(n):
            parents = [i for i in range(n) if A_gt[i, j] > 0 and tps[i] == tps[j] - 1]
            if len(parents) >= 2:
                affs = sorted((P[i, j].item() for i in parents), reverse=True)
                first.append(affs[0])
                second.append(affs[1])
    import numpy as np

    return {
        "n_merge_children": len(second),
        "mean_first_parent_affinity": float(np.mean(first)) if first else float("nan"),
        "mean_second_parent_affinity": float(np.mean(second)) if second else float("nan"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies", type=int, default=40)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--no-warm-start", action="store_true")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    torch.manual_seed(0)
    print(f"Generating {args.movies} synthetic movies ...")
    full = SyntheticMergeDataset(n_movies=args.movies, seed=0)
    print(f"  {len(full)} windows (merges={full.total_merges}, divisions={full.total_divisions})")

    n_val = max(1, int(0.15 * len(full)))
    train_ds, val_ds = random_split(full, [len(full) - n_val, n_val],
                                    generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = build_model(causal_norm="none", warm_start=not args.no_warm_start)

    print("\n[before training] 2nd-parent affinity on val merges:")
    val_samples = [val_ds[i] for i in range(len(val_ds))]
    print(" ", second_parent_affinity(model, val_samples))

    lit = MergeLightningModule(model, lr=args.lr)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        log_every_n_steps=10,
    )
    trainer.fit(lit, train_loader, val_loader)

    print("\n[after training] 2nd-parent affinity on val merges:")
    print(" ", second_parent_affinity(model, val_samples))

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"\nsaved merge-capable model -> {args.out}")


if __name__ == "__main__":
    main()
