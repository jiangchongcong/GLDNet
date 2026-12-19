# GLDNet

GLDNet is a lightweight single-image super-resolution model for thermal images.
This repository provides training and evaluation configurations
for FLIR and LLVIP at ×2 and ×4.

GLDNet uses Global-Local Modeling (GLM) to split features with the DCT. The
Adaptive Cosine Neural Operator (ACNO) processes cropped low-frequency
coefficients. A spatial depthwise convolution refines high-frequency details.
Multi-Kernel Gated Refinement (MKGR) then combines depthwise convolutions at
multiple scales with a learned gate.

![GLDNet architecture, GLM, and MKGR as shown in the paper](assets/gldnet-architecture.png)

## Repository layout

| Path | Contents |
| --- | --- |
| `FLIR/` | FLIR train and test configurations and launcher |
| `LLVIP/` | LLVIP train and test configurations and launcher |

## Setup

Use Python 3.10 and install a matching CUDA build of PyTorch and torchvision.
The reference environment used PyTorch 1.13.1 and torchvision 0.14.1. Then
install the additional dependencies:

```bash
python -m pip install 'numpy<2' 'opencv-python<4.12' einops lmdb pyyaml scipy timm tqdm
```

The included configurations use the custom DCT. To use the optional
`torch_dct` backend, install `torch-dct==0.1.6` and set
`network_g.dct_backend: torch_dct` in both train and test configurations.

## Data preparation

Prepare paired HR and bicubic LR images for FLIR and LLVIP. Run commands
from the repository root. By default, the YAML files look for the following
locations relative to that root:

```text
../datasets/TIR/<Train|Val|Test>/<FLIR|LLVIP>/
  HR/
  LR_bicubic/
    X2/
    X4/
```

An HR image named `image.jpg` pairs with `imagex2.jpg` in `X2/` and
`imagex4.jpg` in `X4/`. Set `dataroot_gt`, `dataroot_lq`, and
`filename_tmpl` in the corresponding YAML files if your layout differs.
Use the desired dataset split when reproducing or comparing results.

## Training

The launchers accept `2` or `4` as the upscaling factor. For example:

```bash
CUDA_VISIBLE_DEVICES=0 bash FLIR/train.sh 2
CUDA_VISIBLE_DEVICES=0 bash LLVIP/train.sh 4
```

Select the training batch size in `datasets.train.batch_size_per_gpu`.
Training saves checkpoints and training states under `experiments/`.
Use the same training configuration with `--auto_resume` to resume a run.

## Evaluation

Set `path.pretrain_network_g` to a checkpoint trained with the matching scale
and architecture configuration. The defaults point to the corresponding
`net_g_latest.pth` saved by training.

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/test.sh FLIR 2
CUDA_VISIBLE_DEVICES=0 bash tools/test.sh LLVIP 4
```

Test logs are written to `results/`.
