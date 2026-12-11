import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import BENCHMARKS, LAYOUTS, RadarDataset
from simvp import SimVP


def seed_everything(seed):
    """Seed RNGs only when requested; preserve the cuDNN settings."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def save_weights(model, path):
    """Export a plain CPU tensor dictionary, without state_dict metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {
        key: value.detach().cpu().contiguous().clone()
        for key, value in model.state_dict().items()
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(weights, temporary)
    temporary.replace(path)


def load_weights(model, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if (
        type(weights) is not dict
        or not weights
        or not all(
            isinstance(key, str) and type(value) is torch.Tensor
            for key, value in weights.items()
        )
    ):
        raise ValueError("Expected a plain dictionary containing only model tensors.")
    if not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError("The checkpoint contains nonfinite model tensors.")
    model.load_state_dict(weights, strict=True)


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=tuple(BENCHMARKS))
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--value-scale", type=float)
    parser.add_argument("--layout", choices=("auto", *LAYOUTS), default="auto")
    parser.add_argument("--resize", action="store_true", default=None)
    parser.add_argument(
        "--filter-sevir-ones",
        action="store_true",
        default=False,
        help="Exclude SEVIR sequences containing raw value 1 in inputs or targets.",
    )
    parser.add_argument("--hid-s", type=int, default=16)
    parser.add_argument("--hid-t", type=int, default=256)
    parser.add_argument("--spatial-layers", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=8)
    return parser


def build_model(args):
    return SimVP(
        hid_S=args.hid_s,
        hid_T=args.hid_t,
        N_S=args.spatial_layers,
        N_T=args.temporal_layers,
    )


def make_loader(
    args, path, split, *, batch_size=1, shuffle=False, group=None, require_target=True
):
    if args.workers < 0 or batch_size < 1:
        raise ValueError("workers must be nonnegative and batch_size must be positive.")
    data = RadarDataset(
        path,
        args.dataset,
        split,
        layout=args.layout,
        value_scale=args.value_scale,
        image_size=args.image_size,
        resize=args.resize,
        group=group,
        require_target=require_target,
        filter_sevir_ones=args.filter_sevir_ones,
    )
    generator = (
        torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    )
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=str(args.device).startswith("cuda"),
        generator=generator,
        worker_init_fn=seed_worker if args.seed is not None else None,
    )
