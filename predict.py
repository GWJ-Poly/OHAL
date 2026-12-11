from pathlib import Path

import h5py
import torch
from tqdm import tqdm

from utils import build_model, common_parser, load_weights, make_loader, seed_everything


def main(argv=None):
    parser = common_parser(
        "Predict twenty frames from five observations in an HDF5 test split."
    )
    parser.add_argument("--input", "--test", dest="input", required=True)
    parser.add_argument("--group")
    parser.add_argument("--checkpoint", required=True, help="Path to model weights.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    checkpoint = args.checkpoint
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists; choose a new filename.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    device = torch.device(args.device)
    model = build_model(args).to(device).eval()
    load_weights(model, checkpoint)
    loader = make_loader(
        args, args.input, "test", group=args.group, require_target=False
    )
    if not len(loader.dataset):
        loader.dataset.close()
        parser.error("No input sequences remain after filtering.")
    size = loader.dataset.image_size
    try:
        with h5py.File(temporary, "w") as handle, torch.inference_mode():
            predictions = handle.create_dataset(
                "prediction",
                shape=(len(loader.dataset), 20, 1, size, size),
                dtype="float32",
                chunks=(1, 20, 1, size, size),
                compression="lzf",
            )
            handle.attrs.update(
                dataset=args.dataset, sample_layout="TCHW", value_scale=1.0
            )
            handle.create_dataset(
                "source_index",
                data=[
                    loader.dataset.source_index(i) for i in range(len(loader.dataset))
                ],
            )
            for index, observations in enumerate(tqdm(loader, desc="Prediction")):
                observations = observations.to(device, dtype=torch.float32)
                if not torch.isfinite(observations).all():
                    raise FloatingPointError(f"Nonfinite input at sample {index}.")
                prediction = model(observations)
                if not torch.isfinite(prediction).all():
                    raise FloatingPointError(f"Nonfinite forecast at sample {index}.")
                predictions[index] = prediction[0].cpu().numpy()
        temporary.replace(output)
    finally:
        loader.dataset.close()
        temporary.unlink(missing_ok=True)
    print(f"Saved {len(loader.dataset)} forecasts to {output}:/prediction")


if __name__ == "__main__":
    main()
