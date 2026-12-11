"""Evaluate a released SimVP checkpoint using only the requested metrics."""

import json
from pathlib import Path

import torch

from metrics import evaluate, save_csv
from utils import build_model, common_parser, load_weights, make_loader, seed_everything


def main(argv=None):
    parser = common_parser(
        "Evaluate SimVP: CSI by threshold, mean CSI/HSS, LPIPS, and SSIM."
    )
    parser.add_argument("--test", required=True)
    parser.add_argument("--group")
    parser.add_argument("--checkpoint", required=True, help="Path to model weights.")
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--frame-batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive.")
    seed_everything(args.seed)
    checkpoint = args.checkpoint
    output = args.output or Path("outputs") / f"{args.dataset}.csv"
    device = torch.device(args.device)
    model = build_model(args).to(device)
    load_weights(model, checkpoint)
    loader = make_loader(
        args, args.test, "test", batch_size=args.batch_size, group=args.group
    )
    try:
        result = evaluate(
            model, loader, args.dataset, device, frame_batch_size=args.frame_batch_size
        )
    finally:
        loader.dataset.close()
    save_csv(output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
