import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler, Subset

from models.gap_net import Sentinel2ResUNet
from datasets.raster_datasets import S2S1GapFractionNPZDataset
import config


def create_training_pixel_weights(
    target: torch.Tensor,
    forest_mask: torch.Tensor,
    forest_bin_weights: torch.Tensor,
    bin_width_fraction: float,
    non_forest_weight: float,
) -> torch.Tensor:
    """
    Assign each forest pixel the weight belonging to its reference-label bin.

    target values must be scaled to [0, 1].
    Nonforest pixels receive the fixed nonforest weight.
    """

    # Label determines the bin. For 5% bins:
    # 0.00–0.05 -> 0
    # 0.05–0.10 -> 1
    # ...
    # 0.95–1.00 -> 19
    bin_indices = torch.floor(
        target.detach().clamp(0.0, 1.0) / bin_width_fraction
    ).long()

    # A target of exactly 1.0 would otherwise produce index 20.
    bin_indices = bin_indices.clamp(
        min=0,
        max=forest_bin_weights.numel() - 1,
    )

    per_forest_pixel_weights = forest_bin_weights[bin_indices]

    return torch.where(
        forest_mask,
        per_forest_pixel_weights,
        torch.full_like(
            per_forest_pixel_weights,
            non_forest_weight,
        ),
    )


class RandomSubsetSampler(Sampler):
    """Draw a new reproducible random subset for every DataLoader epoch."""

    def __init__(self, data_source, num_samples, seed=42):
        self.data_source = data_source
        self.num_samples = min(int(num_samples), len(data_source))

        if self.num_samples < 1:
            raise ValueError("TRAIN_CHIPS_PER_EPOCH must be at least 1.")

        self.generator = torch.Generator().manual_seed(int(seed))

    def __iter__(self):
        indices = torch.randperm(
            len(self.data_source),
            generator=self.generator,
        )[:self.num_samples]
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples


def verify_batch_shapes(
    prediction: torch.Tensor,
    target: torch.Tensor,
    forest_mask: torch.Tensor,
) -> None:
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"Prediction/target mismatch: pred={tuple(prediction.shape)}, "
            f"target={tuple(target.shape)}"
        )
    if forest_mask.shape != target.shape:
        raise RuntimeError(
            f"Forest-mask/target mismatch: mask={tuple(forest_mask.shape)}, "
            f"target={tuple(target.shape)}"
        )


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
log_path = getattr(config, "LOG_PATH", "logs/train_gap_spline_forest.log")
Path(log_path).parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)
logging.info("Starting forest-weighted gap-fraction spline training run")


# -----------------------------------------------------------------------------
# Device and threads
# -----------------------------------------------------------------------------
use_s1 = bool(getattr(config, "USE_S1", True))
logging.info(f"Using S1:{use_s1}")

torch.set_num_threads(getattr(config, "NUM_THREADS", 30))

requested_device = getattr(config, "DEVICE", "cuda")
if requested_device == "cuda" and not torch.cuda.is_available():
    device = torch.device("cpu")
    logging.warning("CUDA requested but unavailable; falling back to CPU.")
else:
    device = torch.device(requested_device)

logging.info(f"Using device: {device}")


# -----------------------------------------------------------------------------
# Datasets
# -----------------------------------------------------------------------------
dataset_arguments = {
    "label_subdir": config.LABEL_SUBDIR,
    "forest_mask_subdir": getattr(
        config,
        "FOREST_MASK_SUBDIR",
        "forest_mask",
    ),
}

train_ds = S2S1GapFractionNPZDataset(
    root_dir=config.TRAIN_ROOT,
    **dataset_arguments,
)

val_ds = S2S1GapFractionNPZDataset(
    root_dir=config.VAL_ROOT,
    **dataset_arguments,
)

logging.info(f"Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)}")

# Fail early if the dataset/model configuration is inconsistent.
first_sample = train_ds[0]

shape_message = (
    "First sample: "
    f"S2={tuple(first_sample['s2'].shape)}, "
    f"label={tuple(first_sample['label'].shape)}, "
    f"mask={tuple(first_sample['forest_mask'].shape)}, "
    f"forest_fraction="
    f"{first_sample['forest_mask'].float().mean().item():.4f}"
)

if use_s1:
    shape_message += f", S1={tuple(first_sample['s1'].shape)}"

logging.info(shape_message)

if first_sample["s2"].shape[0] != config.NUM_BANDS:
    raise RuntimeError(
        f"NUM_BANDS={config.NUM_BANDS}, but S2 contains "
        f"{first_sample['s2'].shape[0]} channels."
    )

if use_s1 and first_sample["s1"].shape[0] != config.S1_BANDS:
    raise RuntimeError(
        f"S1_BANDS={config.S1_BANDS}, but S1 contains "
        f"{first_sample['s1'].shape[0]} channels."
    )

# -----------------------------------------------------------------------------
# DataLoaders
# -----------------------------------------------------------------------------
num_workers = getattr(config, "NUM_WORKERS", 4)
persistent_workers = num_workers > 0

train_chips_per_epoch = min(
    int(getattr(config, "TRAIN_CHIPS_PER_EPOCH", len(train_ds))),
    len(train_ds),
)

train_sampler = RandomSubsetSampler(
    train_ds,
    num_samples=train_chips_per_epoch,
    seed=int(getattr(config, "TRAIN_SEED", 42)),
)

train_loader = DataLoader(
    train_ds,
    batch_size=config.BATCH_SIZE,
    sampler=train_sampler,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=(device.type == "cuda"),
    drop_last=True,
    persistent_workers=persistent_workers,
)

validation_chips = min(
    int(getattr(config, "VALIDATION_CHIPS", len(val_ds))),
    len(val_ds),
)
if validation_chips < 1:
    raise ValueError("VALIDATION_CHIPS must be at least 1.")

validation_generator = torch.Generator().manual_seed(
    int(getattr(config, "VALIDATION_SEED", 42))
)
validation_indices = torch.randperm(
    len(val_ds),
    generator=validation_generator,
)[:validation_chips].tolist()

val_subset = Subset(val_ds, validation_indices)
val_loader = DataLoader(
    val_subset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=(device.type == "cuda"),
    drop_last=False,
    persistent_workers=persistent_workers,
)

logging.info(
    f"Training chips per epoch: {len(train_sampler)} / {len(train_ds)}"
)
logging.info(f"Fixed validation chips: {len(val_subset)} / {len(val_ds)}")


# -----------------------------------------------------------------------------
# Model, loss, optimizer, and scheduler
# -----------------------------------------------------------------------------
model = Sentinel2ResUNet(
    in_channels=config.NUM_BANDS,
    s1_in_channels=config.S1_BANDS,
    use_s1=use_s1,
).to(device)

# -----------------------------------------------------------------------------
# Pixel-loss weights
# -----------------------------------------------------------------------------
non_forest_weight = float(
    getattr(config, "NON_FOREST_WEIGHT", 0.2)
)

if not 0.0 < non_forest_weight <= 1.0:
    raise ValueError(
        "NON_FOREST_WEIGHT must be greater than 0 and no greater than 1."
    )

bin_weights_path = Path(config.BIN_WEIGHTS_PATH)

if not bin_weights_path.is_file():
    raise FileNotFoundError(
        f"Bin-weight JSON does not exist: {bin_weights_path}"
    )

with bin_weights_path.open("r", encoding="utf-8") as file:
    bin_weight_data = json.load(file)

bin_rows = sorted(
    bin_weight_data["bins"],
    key=lambda row: int(row["bin_index"]),
)

expected_indices = list(range(len(bin_rows)))
actual_indices = [
    int(row["bin_index"])
    for row in bin_rows
]

if actual_indices != expected_indices:
    raise RuntimeError(
        "The bin indices in the weight JSON are not consecutive: "
        f"{actual_indices}"
    )

bin_width_percent = float(
    bin_weight_data["bin_width_percent"]
)
bin_width_fraction = bin_width_percent / 100.0

if bin_width_fraction <= 0.0:
    raise ValueError(
        "The bin width in the weight JSON must be positive."
    )

forest_bin_weights = torch.tensor(
    [float(row["weight"]) for row in bin_rows],
    dtype=torch.float32,
    device=device,
)

if forest_bin_weights.numel() < 1:
    raise RuntimeError(
        "No bin weights were found in the JSON file."
    )

if (
    not torch.isfinite(forest_bin_weights).all()
    or torch.any(forest_bin_weights <= 0)
):
    raise RuntimeError(
        f"Invalid forest-bin weights: {forest_bin_weights.tolist()}"
    )

logging.info(
    f"Loaded {forest_bin_weights.numel()} canopy-cover bin weights "
    f"from {bin_weights_path}"
)
logging.info(
    f"Bin width: {bin_width_percent:.1f} percentage points"
)
logging.info(
    f"Forest-bin weights: {forest_bin_weights.tolist()}"
)
logging.info(
    f"Nonforest weight: {non_forest_weight:.3f}"
)


criterion = torch.nn.SmoothL1Loss(beta=0.05, reduction="none")
optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

use_amp = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
accum_steps = max(1, int(getattr(config, "ACCUM_STEPS", 4)))

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5,
    threshold=1e-4,
    min_lr=1e-6,
)

best_val_forest_rmse = float("inf")

model_out = getattr(
    config,
    "MODEL_OUT",
    "models/output/gap_spline_forest_weighted_best.pth",
)
Path(model_out).parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------
for epoch in range(config.EPOCHS):
    model.train()

    train_weighted_loss_sum = 0.0
    train_weight_sum = 0.0
    train_all_sse = 0.0
    train_all_n = 0
    train_forest_sse = 0.0
    train_forest_n = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader):
        s2 = batch["s2"].to(device, non_blocking=True).float()

        if use_s1:
            s1 = batch["s1"].to(device, non_blocking=True).float()
        else:
            s1 = None

        y = batch["label"].to(device, non_blocking=True).float()
        forest_mask = batch["forest_mask"].to(
            device,
            non_blocking=True,
        ).bool()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(s2, s1)
            verify_batch_shapes(pred, y, forest_mask)

            loss_map = criterion(pred, y)
            weights = create_training_pixel_weights(
                target=y,
                forest_mask=forest_mask,
                forest_bin_weights=forest_bin_weights,
                bin_width_fraction=bin_width_fraction,
                non_forest_weight=non_forest_weight,
            )
            weighted_loss_sum = torch.sum(loss_map * weights)
            weight_sum = torch.sum(weights)
            raw_loss = weighted_loss_sum / weight_sum
            loss = raw_loss / accum_steps

        scaler.scale(loss).backward()

        train_weighted_loss_sum += weighted_loss_sum.detach().float().item()
        train_weight_sum += weight_sum.detach().float().item()

        pred_metric = pred.detach().float().clamp(0.0, 1.0)
        diff = pred_metric - y.float()

        train_all_sse += torch.sum(diff * diff).item()
        train_all_n += diff.numel()

        forest_diff = diff[forest_mask]
        train_forest_sse += torch.sum(forest_diff * forest_diff).item()
        train_forest_n += forest_diff.numel()

        do_step = (
            (step + 1) % accum_steps == 0
            or (step + 1) == len(train_loader)
        )

        if do_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)


    avg_train_loss = train_weighted_loss_sum / max(train_weight_sum, 1.0)
    avg_train_all_rmse = (
        train_all_sse / max(train_all_n, 1)
    ) ** 0.5
    avg_train_forest_rmse = (
        train_forest_sse / max(train_forest_n, 1)
    ) ** 0.5

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------
    val_every = int(getattr(config, "VAL_EVERY", 1))
    do_val = (
        (epoch + 1) % val_every == 0
        or (epoch + 1) == config.EPOCHS
    )

    if do_val:
        model.eval()

        val_forest_loss_sum = 0.0
        val_forest_n = 0
        val_all_sse = 0.0
        val_all_n = 0
        val_forest_sse = 0.0

        with torch.no_grad():
            for batch in val_loader:
                s2 = batch["s2"].to(device, non_blocking=True).float()

                if use_s1:
                    s1 = batch["s1"].to(device, non_blocking=True).float()
                else:
                    s1 = None
                
                y = batch["label"].to(device, non_blocking=True).float()
                forest_mask = batch["forest_mask"].to(
                    device,
                    non_blocking=True,
                ).bool()

                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=use_amp,
                ):
                    pred = model(s2, s1)
                    verify_batch_shapes(pred, y, forest_mask)
                    loss_map = criterion(pred, y)

                # Forest-only validation loss.
                val_forest_loss_sum += (
                    loss_map[forest_mask].detach().float().sum().item()
                )
                batch_forest_n = int(forest_mask.sum().item())
                val_forest_n += batch_forest_n

                pred_metric = pred.float().clamp(0.0, 1.0)
                diff = pred_metric - y.float()

                val_all_sse += torch.sum(diff * diff).item()
                val_all_n += diff.numel()

                forest_diff = diff[forest_mask]
                val_forest_sse += torch.sum(
                    forest_diff * forest_diff
                ).item()

        if val_forest_n == 0:
            raise RuntimeError(
                "The fixed validation subset contains no forest pixels."
            )

        avg_val_forest_loss = val_forest_loss_sum / val_forest_n
        avg_val_all_rmse = (val_all_sse / max(val_all_n, 1)) ** 0.5
        avg_val_forest_rmse = (
            val_forest_sse / val_forest_n
        ) ** 0.5

        # Forest performance controls both LR scheduling and checkpoint choice.
        scheduler.step(avg_val_forest_rmse)
        current_lr = optimizer.param_groups[0]["lr"]

        logging.info(
            f"Epoch {epoch + 1}/{config.EPOCHS} - "
            f"Train weighted loss: {avg_train_loss:.4f}, "
            f"all RMSE: {avg_train_all_rmse:.4f}, "
            f"forest RMSE: {avg_train_forest_rmse:.4f} | "
            f"Val forest loss: {avg_val_forest_loss:.4f}, "
            f"all RMSE: {avg_val_all_rmse:.4f}, "
            f"forest RMSE: {avg_val_forest_rmse:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        if avg_val_forest_rmse < best_val_forest_rmse:
            best_val_forest_rmse = avg_val_forest_rmse

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_forest_rmse": best_val_forest_rmse,
                "val_all_rmse": avg_val_all_rmse,
                "non_forest_weight": non_forest_weight,
            }

            torch.save(checkpoint, model_out)
            logging.info(
                f"Saved new best forest model to {model_out} "
                f"(forest RMSE={best_val_forest_rmse:.4f})"
            )

    else:
        current_lr = optimizer.param_groups[0]["lr"]
        logging.info(
            f"Epoch {epoch + 1}/{config.EPOCHS} - "
            f"Train weighted loss: {avg_train_loss:.4f}, "
            f"all RMSE: {avg_train_all_rmse:.4f}, "
            f"forest RMSE: {avg_train_forest_rmse:.4f} | "
            f"Val skipped | LR: {current_lr:.2e}"
        )
