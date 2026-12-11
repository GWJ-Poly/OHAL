"""Train SimVP with OHAL"""

import csv
import json
import math
from pathlib import Path
import warnings

import torch
from tqdm import tqdm

from data import BENCHMARKS
from metrics import evaluate
from ohal import OHAL
from utils import (
    build_model,
    common_parser,
    load_weights,
    make_loader,
    save_weights,
    seed_everything,
)


def temperature_for_epoch(epoch, switch_epoch):
    """epoch is zero-based: complete switch_epoch epochs before switching."""
    return 1e-5 if epoch < switch_epoch else 1e-3


def train_epoch(model, criterion, loader, optimizer, device):
    model.train()
    total = samples = skipped = 0
    for observations, target in tqdm(loader, desc="Training", leave=False):
        optimizer.zero_grad(set_to_none=True)
        observations = observations.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)
        if not (torch.isfinite(observations).all() and torch.isfinite(target).all()):
            warnings.warn(
                "Skipping a batch with nonfinite observations or targets.",
                RuntimeWarning,
            )
            skipped += 1
            continue
        prediction = model(observations)
        try:
            loss = criterion(prediction, target)
        except FloatingPointError as error:
            warnings.warn(f"Skipping a batch: {error}", RuntimeWarning)
            skipped += 1
            continue
        if loss is None or not torch.isfinite(loss).item():
            warnings.warn("Skipping a batch with a nonfinite loss.", RuntimeWarning)
            skipped += 1
            continue
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            warnings.warn("Skipping a batch with nonfinite gradients.", RuntimeWarning)
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            continue
        optimizer.step()
        total += loss.detach().item() * len(observations)
        samples += len(observations)
    optimizer.zero_grad(set_to_none=True)
    if not samples:
        warnings.warn(
            "Every training batch was skipped; this epoch made no updates.",
            RuntimeWarning,
        )
        return None, skipped
    return total / samples, skipped


def main(argv=None):
    parser = common_parser("Train SimVP with OHAL on independent HDF5 splits.")
    parser.set_defaults(seed=None)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--train-group")
    parser.add_argument("--validation-group")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--weights",
        help="Initialize model tensors only; optimizer and epoch are reset.",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--switch-epoch", type=int)
    parser.add_argument("--chamfer-iterations", type=int, default=5)
    parser.add_argument("--root-exponent", type=float, default=1 / 16)
    parser.add_argument("--min-spacing", type=float, default=2 / 255)
    parser.add_argument("--min-thresh-count", type=int, default=3)
    parser.add_argument("--max-thresh-count", type=int, default=18)
    parser.add_argument("--lambda-reg", type=float, default=0.5)
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("epochs and learning-rate must be positive.")
    if Path(args.train).resolve() == Path(args.validation).resolve():
        parser.error("Use independent train and validation files.")
    benchmark = BENCHMARKS[args.dataset]
    switch_epoch = (
        benchmark.switch_epoch if args.switch_epoch is None else args.switch_epoch
    )
    if switch_epoch < 0:
        parser.error("switch-epoch must be nonnegative.")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history = output / "history.csv"
    if history.exists():
        parser.error(
            "output-dir already contains a training run; choose a new directory."
        )
    seed_everything(args.seed)
    device = torch.device(args.device)
    model = build_model(args).to(device)
    if args.weights:
        load_weights(model, args.weights)
    criterion = OHAL(
        benchmark.loss_thresholds,
        mahdl_fixed_thresholds=benchmark.mahdl_fixed_thresholds,
        chamfer_iterations=args.chamfer_iterations,
        min_spacing=args.min_spacing,
        min_thresh_count=args.min_thresh_count,
        max_thresh_count=args.max_thresh_count,
        lambda_reg=args.lambda_reg,
        root_exponent=args.root_exponent,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_loader = make_loader(
        args,
        args.train,
        "train",
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        group=args.train_group,
    )
    # Batch one preserves the supplied models' historical skip assembly.
    validation_loader = make_loader(
        args, args.validation, "validation", group=args.validation_group
    )
    print(
        f"Training sequences: {len(train_loader.dataset)}; validation sequences: {len(validation_loader.dataset)}",
        flush=True,
    )
    configuration = {
        **vars(args),
        "switch_epoch": switch_epoch,
        "fixed_thresholds": benchmark.loss_thresholds,
        "mahdl_fixed_thresholds": benchmark.mahdl_fixed_thresholds,
        "image_size": train_loader.dataset.image_size,
    }
    (output / "config.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
    )
    fields = (
        "epoch",
        "k",
        "train_loss",
        "skipped_batches",
        "validation_mean_csi",
        "validation_mean_hss",
    )
    best = -math.inf
    try:
        with history.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for epoch in range(args.epochs):
                criterion.set_k(temperature_for_epoch(epoch, switch_epoch))
                loss, skipped = train_epoch(
                    model, criterion, train_loader, optimizer, device
                )
                if loss is None:
                    writer.writerow(
                        dict(
                            epoch=epoch + 1,
                            k=criterion.get_k(),
                            skipped_batches=skipped,
                        )
                    )
                    stream.flush()
                    print(
                        f"Epoch {epoch + 1}/{args.epochs}: no valid updates, skipped={skipped}",
                        flush=True,
                    )
                    continue
                scores = evaluate(
                    model, validation_loader, args.dataset, device, perceptual=False
                )
                score = scores["mean_csi"]
                writer.writerow(
                    dict(
                        epoch=epoch + 1,
                        k=criterion.get_k(),
                        train_loss=loss,
                        skipped_batches=skipped,
                        validation_mean_csi=score,
                        validation_mean_hss=scores["mean_hss"],
                    )
                )
                stream.flush()
                rendered_score = "undefined" if score is None else f"{score:.6f}"
                print(
                    f"Epoch {epoch + 1}/{args.epochs}: k={criterion.get_k():g}, "
                    f"loss={loss:.6f}, validation CSI={rendered_score}, skipped={skipped}",
                    flush=True,
                )
                save_weights(model, output / "last.pt")
                if score is not None and score > best:
                    best = score
                    save_weights(model, output / "best.pt")
    finally:
        train_loader.dataset.close()
        validation_loader.dataset.close()
    if best == -math.inf:
        warnings.warn(
            "No best checkpoint was selected; inspect history.csv for skipped epochs or undefined validation scores.",
            RuntimeWarning,
        )
    else:
        print(f"Best validation CSI: {best:.6f}; weights: {output / 'best.pt'}")


if __name__ == "__main__":
    main()
