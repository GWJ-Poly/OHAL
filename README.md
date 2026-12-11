# OHAL with SimVP

## Environment

Python 3.10+ and PyTorch 2.5+ with matching torchvision. For GPU execution, install a CUDA-compatible PyTorch build.

```bash
python -m pip install -r requirements.txt
```

LPIPS downloads the pretrained AlexNet backbone on first evaluation.

## Training

```bash
python train.py --dataset hko7 --train "path to train_dataset.h5" --validation "path to val_dataset.h5" --output-dir runs/hko7 --device cuda:0
python train.py --dataset sevir --train "path to train_dataset.h5" --validation "path to val_dataset.h5" --output-dir runs/sevir --device cuda:0
python train.py --dataset shanghai --train "path to train_dataset.h5" --validation "path to val_dataset.h5" --output-dir runs/shanghai --device cuda:0
python train.py --dataset meteonet --train "path to train_dataset.h5" --validation "path to val_dataset.h5" --output-dir runs/meteonet --device cuda:0
```

All loaders default to `shuffle=False`; training and inference use no fixed seed by default. Both DOL and MAHDL use `k=1e-5` for epochs 1-100 on Shanghai/MeteoNet and 1-30 on HKO-7/SEVIR, then `k=1e-3`. Defaults: `n=1/16`, `T=5`, minimum threshold spacing `2/255`. SEVIR value-1 filtering is off; add `--filter-sevir-ones` to enable it. If the validation file stores its split under `/test`, add `--validation-group test`.

## Inference

Evaluate a downloaded checkpoint:

```bash
python evaluate.py --dataset hko7 --test "path to test_dataset.h5" --checkpoint "path to pretrain weight" --device cuda:0 --output outputs/hko7.csv
python evaluate.py --dataset sevir --test "path to test_dataset.h5" --checkpoint "path to pretrain weight" --device cuda:0 --output outputs/sevir.csv
python evaluate.py --dataset shanghai --test "path to test_dataset.h5" --checkpoint "path to pretrain weight" --device cuda:0 --output outputs/shanghai.csv
python evaluate.py --dataset meteonet --test "path to test_dataset.h5" --checkpoint "path to pretrain weight" --device cuda:0 --output outputs/meteonet.csv
```

Use `--checkpoint runs/<dataset>/best.pt` to evaluate trained weights. Add `--batch-size 8` for batched evaluation. CSV outputs contain per-threshold CSI, mean CSI, mean HSS, LPIPS, and SSIM.

Export forecasts without computing metrics:

```bash
python predict.py --dataset shanghai --input "path to test_dataset.h5" --checkpoint "path to pretrain weight" --device cuda:0 --output outputs/shanghai_predictions.h5
```

## Pretrained weights

[Download pretrained weights from Google Drive](https://drive.google.com/drive/folders/1dZ-rK2DifwJe6Q6rkwGSBORKR0RX-uIZ?usp=sharing)
