"""Overlap and Hausdorff Alignment Loss (OHAL)."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class OHAL(nn.Module):
    """DOL and MAHDL for tensors shaped [batch, time, channel, height, width].
    """

    def __init__(
        self,
        fixed_thresholds,
        k=1e-5,
        eps=1e-8,
        lambda_reg=0.5,
        min_spacing=2 / 255,
        min_thresh_count=3,
        max_thresh_count=18,
        chamfer_iterations=5,
        root_exponent=1 / 16,
        use_quantiles=False,
        mahdl_fixed_thresholds=None,
    ):
        super().__init__()
        self.fixed_thresholds = tuple(float(t) for t in fixed_thresholds)
        self.mahdl_fixed_thresholds = (
            None
            if mahdl_fixed_thresholds is None
            else tuple(float(t) for t in mahdl_fixed_thresholds)
        )
        self.eps = float(eps)
        self.lambda_reg = float(lambda_reg)
        self.min_spacing = float(min_spacing)
        self.min_thresh_count = int(min_thresh_count)
        self.max_thresh_count = int(max_thresh_count)
        self.chamfer_iterations = int(chamfer_iterations)
        self.root_exponent = float(root_exponent)
        self.use_quantiles = bool(use_quantiles)
        if not all(math.isfinite(t) for t in self.fixed_thresholds):
            raise ValueError("Fixed thresholds must be finite.")
        if self.mahdl_fixed_thresholds is not None and not all(
            math.isfinite(t) for t in self.mahdl_fixed_thresholds
        ):
            raise ValueError("MAHDL fixed thresholds must be finite.")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive.")
        if not math.isfinite(self.lambda_reg) or self.lambda_reg < 0:
            raise ValueError("lambda_reg must be finite and nonnegative.")
        if not math.isfinite(self.min_spacing) or self.min_spacing <= 0:
            raise ValueError("min_spacing must be finite and positive.")
        if not 1 <= self.min_thresh_count <= self.max_thresh_count:
            raise ValueError("Expected 1 <= min_thresh_count <= max_thresh_count.")
        if self.chamfer_iterations < 1:
            raise ValueError("chamfer_iterations must be positive.")
        if not math.isfinite(self.root_exponent) or self.root_exponent <= 0:
            raise ValueError("root_exponent must be finite and positive.")
        self.set_k(k)

    def set_k(self, k):
        """Set the sigmoid temperature for both DOL and MAHDL."""
        if not math.isfinite(float(k)) or float(k) <= 0:
            raise ValueError("k must be finite and positive.")
        self.k = float(k)

    def get_k(self):
        return self.k

    @staticmethod
    def _zero(prediction):
        return prediction.reshape(-1)[0] * 0

    def adaptive_threshold_generation(self, prediction, target):
        """Sample the nonzero range and merge in-range fixed thresholds."""
        values = torch.cat((prediction.reshape(-1), target.reshape(-1))).detach()
        low, high = values.min().item(), values.max().item()
        span = high - low
        nonzero = values[values != 0]
        nonzero_low = nonzero.min().item() if nonzero.numel() else low
        fixed = [t for t in self.fixed_thresholds if low - 1e-12 <= t <= high + 1e-12]
        if self.use_quantiles and nonzero.numel():
            quantiles = torch.linspace(
                0, 1, self.max_thresh_count, device=values.device
            )
            sampled = torch.quantile(nonzero, quantiles).tolist()
        elif self.use_quantiles:
            sampled = [low, high]
        else:
            count = min(
                self.max_thresh_count,
                max(self.min_thresh_count, int(span / self.min_spacing) + 1),
            )
            sampled = torch.linspace(
                nonzero_low, high, count, device=values.device
            ).tolist()
        tolerance = max(self.min_spacing / 2, span * 1e-9)
        merged = []
        for threshold in sorted(set(sampled + fixed)):
            if not merged or abs(threshold - merged[-1]) > tolerance:
                merged.append(threshold)
        return merged or [low, high], fixed

    def chamfer_distance_transform(self, mask):
        """Approximate distance maps with alternating 3x3 updates (Eqs. 5-7)."""
        maximum = float(mask.shape[-2] + mask.shape[-1])
        distance = (1 - mask) * maximum
        diagonal = math.sqrt(2)
        for _ in range(self.chamfer_iterations):
            padded = F.pad(distance, (1, 1, 1, 1), value=maximum)
            distance = (
                torch.stack(
                    (
                        padded[:, :, :-2, 1:-1] + 1,
                        padded[:, :, 1:-1, :-2] + 1,
                        padded[:, :, :-2, :-2] + diagonal,
                        padded[:, :, :-2, 2:] + diagonal,
                        padded[:, :, 1:-1, 1:-1],
                    )
                )
                .min(dim=0)
                .values
            )
            padded = F.pad(distance, (1, 1, 1, 1), value=maximum)
            distance = (
                torch.stack(
                    (
                        padded[:, :, 2:, 1:-1] + 1,
                        padded[:, :, 1:-1, 2:] + 1,
                        padded[:, :, 2:, 2:] + diagonal,
                        padded[:, :, 2:, :-2] + diagonal,
                        padded[:, :, 1:-1, 1:-1],
                    )
                )
                .min(dim=0)
                .values
            )
        return distance

    def densely_sampled_overlap_loss(self, prediction, target, thresholds):
        """DOL: threshold-averaged soft IoU and range regularization (Eqs. 1-4)."""
        total = self._zero(prediction)
        for threshold in thresholds:
            predicted = torch.sigmoid((prediction - threshold) / self.k)
            observed = torch.sigmoid((target - threshold) / self.k)
            intersection = (predicted * observed).sum()
            union = predicted.sum() + observed.sum() - intersection
            if union.item() != 0:
                total = total + (1 - (intersection + self.eps) / (union + self.eps))
        regularization = (
            self.lambda_reg
            * (
                (prediction - 1).clamp_min(0).square()
                + (-prediction).clamp_min(0).square()
            ).mean()
        )
        return total / len(thresholds) + regularization

    def multi_threshold_average_hausdorff_distance_loss(
        self, prediction, target, thresholds
    ):
        """MAHDL: bidirectional distances on fixed thresholds (Eqs. 8-9)."""
        total = self._zero(prediction)
        if not thresholds:
            return total
        height, width = prediction.shape[-2:]
        for threshold in thresholds:
            predicted = torch.sigmoid((prediction - threshold) / self.k)
            observed = torch.sigmoid((target - threshold) / self.k)
            predicted_mass, observed_mass = predicted.sum(), observed.sum()
            if predicted_mass.item() < 1e-6 and observed_mass.item() < 1e-6:
                continue
            observed_distance = self.chamfer_distance_transform(
                observed.reshape(-1, 1, height, width)
            ).reshape_as(prediction)
            predicted_distance = self.chamfer_distance_transform(
                predicted.reshape(-1, 1, height, width)
            ).reshape_as(prediction)
            predicted_to_truth = self._zero(prediction)
            truth_to_predicted = self._zero(prediction)
            if predicted_mass.item() >= 1e-6:
                predicted_to_truth = (predicted * observed_distance).sum() / (
                    predicted_mass + self.eps
                )
            if observed_mass.item() >= 1e-6:
                truth_to_predicted = (observed * predicted_distance).sum() / (
                    observed_mass + self.eps
                )
            average_distance = (predicted_to_truth + truth_to_predicted) / 2
            total = total + average_distance.pow(self.root_exponent)
        return total / len(thresholds)

    def forward(self, prediction, target):
        """Return the reference loss, or None when the batch is nonfinite."""
        if prediction.shape != target.shape or prediction.ndim != 5:
            raise ValueError("Prediction and target must share shape [B,T,C,H,W].")
        if not prediction.numel():
            raise ValueError("OHAL received an empty tensor.")
        # Float32 reductions avoid half-precision overflow without clipping data.
        prediction, target = prediction.float(), target.float()
        if not (torch.isfinite(prediction).all() and torch.isfinite(target).all()):
            return None
        low = min(prediction.min().item(), target.min().item())
        high = max(prediction.max().item(), target.max().item())
        if abs(high - low) < 1e-12:
            return self._zero(prediction)
        thresholds, fixed = self.adaptive_threshold_generation(prediction, target)
        if self.mahdl_fixed_thresholds is not None:
            fixed = [
                t
                for t in self.mahdl_fixed_thresholds
                if low - 1e-12 <= t <= high + 1e-12
            ]
        dol = self.densely_sampled_overlap_loss(prediction, target, thresholds)
        if not torch.isfinite(dol).item() or dol.item() > math.log(
            torch.finfo(dol.dtype).max
        ):
            return None
        mahdl = self.multi_threshold_average_hausdorff_distance_loss(
            prediction, target, fixed
        )
        loss = torch.exp(dol) + mahdl
        if not torch.isfinite(loss).item():
            return None
        return loss
