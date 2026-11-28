"""
Usage:
    python3 -m homework.train_planner --model_name mlp_planner
"""

import argparse

import numpy as np
import torch

from .datasets.road_dataset import load_data
from .metrics import PlannerMetric
from .models import MODEL_FACTORY, load_model, save_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", choices=MODEL_FACTORY, default="mlp_planner")
    parser.add_argument("--train_path", default="drive_data/train")
    parser.add_argument("--val_path", default="drive_data/val")
    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cache_data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    np.random.seed(2024)
    torch.manual_seed(2024)
    torch.set_float32_matmul_precision("high")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = load_model(args.model_name, with_weights=args.resume).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epoch, eta_min=args.lr * 0.02
    )
    loss_fn = torch.nn.L1Loss()

    transform_pipeline = "default" if args.model_name == "cnn_planner" else "state_only"
    train_data = load_data(
        args.train_path,
        transform_pipeline=transform_pipeline,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_data = load_data(
        args.val_path,
        transform_pipeline=transform_pipeline,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=False,
    )

    cached_data = {}
    if args.cache_data:
        for phase, data in (("train", train_data), ("val", val_data)):
            batches = list(data)
            cached_data[phase] = {
                key: torch.cat([batch[key] for batch in batches]).to(device)
                for key in batches[0]
            }
            print(f"Cached {phase} data on {device}", flush=True)

    error_limits = (0.3, 0.45) if args.model_name == "cnn_planner" else (0.2, 0.6)
    best_val_error = float("inf")

    for epoch in range(-1 if args.resume else 0, args.num_epoch):
        for phase, data in (("train", train_data), ("val", val_data)):
            training = phase == "train"
            if epoch == -1 and training:
                continue
            model.train(training)
            metric = PlannerMetric()
            total_loss = 0.0

            if args.cache_data:
                tensors = cached_data[phase]
                num_samples = tensors["waypoints"].shape[0]
                indices = (
                    torch.randperm(num_samples, device=device)
                    if training
                    else torch.arange(num_samples, device=device)
                )
                data = (
                    {key: value[index] for key, value in tensors.items()}
                    for index in indices.split(args.batch_size)
                )

            for batch in data:
                batch = {key: value.to(device) for key, value in batch.items()}
                waypoints = batch["waypoints"]
                waypoints_mask = batch["waypoints_mask"]
                valid_waypoints = waypoints_mask.sum().item()

                if valid_waypoints == 0:
                    continue

                if training:
                    optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(training):
                    predictions = model(**batch)
                    loss = loss_fn(predictions[waypoints_mask], waypoints[waypoints_mask])

                    if training:
                        loss.backward()
                        optimizer.step()

                total_loss += loss.item() * valid_waypoints
                metric.add(predictions, waypoints, waypoints_mask)

            if metric.total == 0:
                raise ValueError(f"No valid waypoints found in the {phase} data")

            metrics = metric.compute()
            print(
                f"Epoch {epoch + 1}/{args.num_epoch} {phase}: "
                f"loss={total_loss / metric.total:.4f} "
                f"longitudinal_error={metrics['longitudinal_error']:.4f} "
                f"lateral_error={metrics['lateral_error']:.4f}",
                flush=True,
            )

            if not training:
                val_error = max(
                    metrics["longitudinal_error"] / error_limits[0],
                    metrics["lateral_error"] / error_limits[1],
                )
                if val_error < best_val_error:
                    best_val_error = val_error
                    output_path = save_model(model)
                    print(f"Saved model to {output_path}", flush=True)

        if epoch >= 0:
            scheduler.step()
