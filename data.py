import math
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from tqdm import tqdm


@dataclass(frozen=True)
class Benchmark:
    image_size: int
    storage_scale: float
    thresholds: tuple
    metric_scale: float
    switch_epoch: int
    training_thresholds: tuple | None = None

    @property
    def loss_thresholds(self):
        if self.training_thresholds is not None:
            return self.training_thresholds
        return tuple(t / self.metric_scale for t in self.thresholds)

    @property
    def mahdl_fixed_thresholds(self):
        return self.loss_thresholds


BENCHMARKS = {
    "hko7": Benchmark(120, 1, (84, 117, 140, 158, 185), 255, 30),
    "sevir": Benchmark(128, 1, (16, 74, 133, 160, 181, 219), 255, 30),
    "shanghai": Benchmark(128, 255, (20, 30, 35, 40), 90, 100),
    "meteonet": Benchmark(128, 90, (12, 18, 24, 32), 90, 100),
}
SPLITS = {
    "train": ("train", "training"),
    "validation": ("validation", "val", "valid"),
    "test": ("test",),
}
LAYOUTS = ("THW", "HWT", "TCHW", "THWC", "HWTC", "HWCT", "CTHW")


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _layout(shape, frames, declared):
    candidates = [
        layout
        for layout in LAYOUTS
        if len(layout) == len(shape)
        and shape[layout.index("T")] == frames
        and ("C" not in layout or shape[layout.index("C")] == 1)
        and shape[layout.index("H")] > 1
        and shape[layout.index("W")] > 1
    ]
    if declared == "auto" and len(candidates) == 1:
        return candidates[0]
    if declared in candidates:
        return declared
    raise ValueError(
        f"Ambiguous layout for {shape}; choose --layout from {candidates}."
    )


class RadarDataset(Dataset):
    """Read independent splits using the original dataset-specific processing."""

    def __init__(
        self,
        path,
        dataset,
        split="train",
        *,
        layout="auto",
        value_scale=None,
        image_size=None,
        group=None,
        resize=None,
        require_target=True,
        filter_sevir_ones=False,
    ):
        self.path = Path(path).expanduser().resolve(strict=True)
        self.benchmark = BENCHMARKS[dataset]
        self.dataset, self.split = dataset, split
        self.require_target = require_target
        self.filter_sevir_ones = bool(filter_sevir_ones)
        self.indices = None
        self.image_size = (
            self.benchmark.image_size if image_size is None else image_size
        )
        if self.image_size < 4 or self.image_size % 4:
            raise ValueError("image_size must be positive and divisible by four.")
        self.resize = dataset in ("shanghai", "meteonet") if resize is None else resize
        self.handle = self.pid = None
        with h5py.File(self.path, "r") as handle:
            if group is not None:
                node = handle[group]
            else:
                matches = [
                    key
                    for key in SPLITS[split]
                    if isinstance(handle.get(key), h5py.Group)
                ]
                if len(matches) > 1:
                    raise ValueError(
                        "Multiple split groups found; select a group explicitly."
                    )
                node = handle[matches[0]] if matches else handle
                if not matches and any(
                    isinstance(handle.get(key), h5py.Group)
                    for aliases in SPLITS.values()
                    for key in aliases
                ):
                    raise ValueError(
                        f"No {split} group. Select the legacy group explicitly."
                    )
            if not isinstance(node, h5py.Group):
                raise ValueError("The selected HDF5 node must be a group.")
            self.group = node.name
            if ("input" not in node and "gt" in node) or (
                require_target and "input" in node and "gt" not in node
            ):
                raise ValueError("Paired files require both input and gt arrays.")
            self.paired = "input" in node
            declared = (
                _text(node.attrs.get("sample_layout", "auto"))
                if layout == "auto"
                else layout
            )
            if self.paired:
                inputs = node["input"]
                targets = node.get("gt") if require_target else None
                if not isinstance(inputs, h5py.Dataset) or (
                    targets is not None and not isinstance(targets, h5py.Dataset)
                ):
                    raise ValueError("input and gt must be HDF5 arrays.")
                self.length = len(inputs)
                if targets is not None and self.length != len(targets):
                    raise ValueError("input and gt have different sample counts.")
                self.layouts = (_layout(inputs.shape[1:], 5, declared),)
                if targets is not None:
                    self.layouts += (_layout(targets.shape[1:], 20, declared),)
                    if np.issubdtype(inputs.dtype, np.integer) != np.issubdtype(
                        targets.dtype, np.integer
                    ):
                        raise ValueError(
                            "input and gt must use the same scale convention."
                        )
            else:
                self.keys = sorted(
                    (key for key in node if key.isascii() and key.isdigit()), key=int
                )
                if not self.keys:
                    raise ValueError(
                        "Expected numbered 25-frame clips starting at key 0."
                    )
                group_name = node.name.rsplit("/", 1)[-1]
                length_names = ("all_len", f"{group_name or split}_len")
                if split == "validation" and not group_name:
                    length_names += ("val_len",)
                declared_lengths = []
                for parent in (node,) if node.name == "/" else (node, handle):
                    for name in set(length_names):
                        if name in parent and isinstance(parent[name], h5py.Dataset):
                            value = np.asarray(parent[name][()]).item()
                            if int(value) != value or int(value) < 1:
                                raise ValueError(
                                    "Declared clip counts must be positive integers."
                                )
                            declared_lengths.append(int(value))
                if len(set(declared_lengths)) > 1:
                    raise ValueError("Conflicting declared clip counts.")
                self.length = (
                    declared_lengths[0] if declared_lengths else len(self.keys)
                )
                required_keys = [str(index) for index in range(self.length)]
                if not all(key in node for key in required_keys):
                    raise ValueError(
                        "Numbered clips do not match the declared clip count."
                    )
                self.keys = required_keys
                self.layouts = (_layout(node[self.keys[0]].shape, 25, declared),)
            if not self.length:
                raise ValueError("The HDF5 split is empty.")
            default_scale = self.benchmark.storage_scale
            if value_scale is None:
                value_scale = node.attrs.get(
                    "value_scale", handle.attrs.get("value_scale", default_scale)
                )
            self.value_scale = float(value_scale)
            if not math.isfinite(self.value_scale) or self.value_scale <= 0:
                raise ValueError("value_scale must be finite and positive.")
            if dataset == "sevir" and self.filter_sevir_ones:
                self.indices = []
                for index in tqdm(
                    range(self.length), desc="SEVIR filtering", leave=False
                ):
                    if self.paired:
                        fields = [node["input"][index]]
                        if "gt" in node:
                            fields.append(node["gt"][index])
                    else:
                        fields = [node[self.keys[index]][()]]
                    # Match skip_value=1, check_on='both', use_isclose=False.
                    if all(not np.any(values == 1) for values in fields):
                        self.indices.append(index)

    def __len__(self):
        return self.length if self.indices is None else len(self.indices)

    def source_index(self, index):
        return (
            range(self.length)[index] if self.indices is None else self.indices[index]
        )

    def close(self):
        if self.handle is not None:
            self.handle.close()
        self.handle = self.pid = None

    def __getstate__(self):
        return {**self.__dict__, "handle": None, "pid": None}

    def _open(self):
        if self.handle is None or self.pid != os.getpid():
            self.close()
            self.handle = h5py.File(self.path, "r")
            self.pid = os.getpid()
        return self.handle[self.group]

    def _frames(self, array, layout):
        order = "TCHW" if "C" in layout else "THW"
        array = array.transpose(tuple(layout.index(key) for key in order))
        if "C" not in layout:
            array = array[:, None]
        frames = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).div_(
            self.value_scale
        )
        if frames.shape[-2:] != (self.image_size, self.image_size):
            if not self.resize:
                raise ValueError(
                    f"Expected {self.image_size}x{self.image_size}; supply prepared data or --resize."
                )
            frames = F.interpolate(
                frames,
                (self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return frames

    def __getitem__(self, index):
        index = self.source_index(index)
        node = self._open()
        if self.paired:
            observed = self._frames(node["input"][index], self.layouts[0])
            if not self.require_target:
                return observed
            return (
                observed,
                self._frames(node["gt"][index], self.layouts[1]),
            )
        frames = self._frames(node[self.keys[index]][()], self.layouts[0])
        return (frames[:5], frames[5:]) if self.require_target else frames[:5]
