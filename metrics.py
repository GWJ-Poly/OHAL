"""CSI by threshold, mean CSI/HSS, LPIPS, and SSIM."""

import csv
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import BENCHMARKS


class SkillScores:
    """Pool contingency counts over every sample, lead, and pixel."""

    def __init__(self, dataset):
        self.benchmark = BENCHMARKS[dataset]
        self.counts = np.zeros((len(self.benchmark.thresholds), 4), dtype=np.int64)

    def update(self, prediction, target):
        integer = self.benchmark.metric_scale == 90
        if integer:
            prediction = (prediction.clamp(0, 1) * 90).to(torch.int64)
            target = (target.clamp(0, 1) * 90).to(torch.int64)
        for index, level in enumerate(self.benchmark.thresholds):
            threshold = level if integer else level / 255
            predicted, observed = prediction >= threshold, target >= threshold
            tp = (predicted & observed).sum().item()
            fp = predicted.sum().item() - tp
            fn = observed.sum().item() - tp
            self.counts[index] += (tp, fp, fn, predicted.numel() - tp - fp - fn)

    def compute(self):
        tp, fp, fn, tn = self.counts.astype(np.float64).T

        def ratio(numerator, denominator):
            return np.divide(
                numerator,
                denominator + 1e-8,
                out=np.full(denominator.shape, np.nan),
                where=denominator != 0,
            )

        def number(value):
            return float(value) if math.isfinite(value) else None

        csi = ratio(tp, tp + fp + fn)
        hss = ratio(
            2 * (tp * tn - fp * fn), (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        )
        result = {
            f"csi_{level}": number(value)
            for level, value in zip(self.benchmark.thresholds, csi)
        }
        result.update(mean_csi=number(csi.mean()), mean_hss=number(hss.mean()))
        return result


class ImageScores:
    """Average over all forecast frames; LPIPS uses RGB copies in [0,1]."""

    def __init__(self, device, frame_batch_size=16):
        import lpips
        from torchmetrics.functional.image import structural_similarity_index_measure

        if frame_batch_size < 1:
            raise ValueError("frame_batch_size must be positive.")
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.lpips.requires_grad_(False)
        self.ssim = structural_similarity_index_measure
        self.frame_batch_size = frame_batch_size
        self.totals = np.zeros(2, dtype=np.float64)
        self.frames = 0

    def update(self, prediction, target):
        channels, height, width = prediction.shape[-3:]
        prediction = prediction.clamp(0, 1).reshape(-1, channels, height, width)
        target = target.clamp(0, 1).reshape_as(prediction)
        for start in range(0, len(prediction), self.frame_batch_size):
            p = prediction[start : start + self.frame_batch_size]
            y = target[start : start + self.frame_batch_size]
            ssim = self.ssim(p, y, data_range=1.0, reduction="none")
            distance = self.lpips(
                p.repeat(1, 3, 1, 1), y.repeat(1, 3, 1, 1), normalize=False
            )
            if not (torch.isfinite(ssim).all() and torch.isfinite(distance).all()):
                raise FloatingPointError("A perceptual metric is not finite.")
            self.totals += (distance.double().sum().item(), ssim.double().sum().item())
            self.frames += len(p)

    def compute(self):
        if not self.frames:
            raise ValueError("No frames were evaluated.")
        distance, similarity = self.totals / self.frames
        return {"lpips": float(distance), "ssim": float(similarity)}


@torch.inference_mode()
def evaluate(model, loader, dataset, device, *, perceptual=True, frame_batch_size=16):
    model.eval()
    skill = SkillScores(dataset)
    images = ImageScores(device, frame_batch_size) if perceptual else None
    samples = 0
    for observations, target in tqdm(loader, desc="Evaluation", leave=False):
        observations = observations.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)
        if not (torch.isfinite(observations).all() and torch.isfinite(target).all()):
            raise FloatingPointError("Evaluation data contains NaN or infinity.")
        prediction = model(observations).float()
        if prediction.shape != target.shape or not torch.isfinite(prediction).all():
            raise FloatingPointError("Invalid forecast shape or nonfinite forecast.")
        skill.update(prediction, target)
        if images is not None:
            images.update(prediction, target)
        samples += len(observations)
    if not samples:
        raise ValueError("No samples were evaluated.")
    result = skill.compute()
    if images is not None:
        result.update(images.compute())
    return result


def save_csv(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
