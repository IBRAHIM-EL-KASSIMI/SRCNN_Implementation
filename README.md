# SRCNN Implementation in PyTorch for Image Super Resolution

This project follows the DebuggerCafe tutorial for implementing the Super-Resolution Convolutional Neural Network (SRCNN) in PyTorch. The goal is to upscale low-resolution RGB images with a small convolutional neural network trained on paired low- and high-resolution image patches.

The repository setup is currently based on Python and PyTorch, but the tutorial implementation files and datasets have not yet been added to this workspace.

## What This Project Covers

- Preparing 32 x 32 image patches from the T91 training dataset.
- Generating 2x bicubic low-resolution patches.
- Combining Set5 and Set14 as a validation set.
- Training a padded SRCNN model that preserves the input spatial dimensions.
- Monitoring training and validation loss and PSNR.
- Saving model weights, checkpoints, graphs, and reconstructed validation images.
- Testing the trained model separately on Set5 and Set14.

## SRCNN Architecture

The implementation uses the three convolutional layers from the SRCNN paper:

| Layer | Operation | Kernel | Output channels |
|---|---|---:|---:|
| Patch extraction | Conv2d | 9 x 9 | 64 |
| Non-linear mapping | Conv2d | 1 x 1 | 32 |
| Reconstruction | Conv2d | 5 x 5 | 3 |

Padding is applied so the output has the same width and height as the input. The network has slightly over 20,000 parameters, compared with 8,032 parameters in the original padding-free Caffe implementation.

## Tutorial Implementation Differences

- **Optimizer:** Adam is used with a single learning rate for the whole network instead of SGD with layer-specific learning rates.
- **Padding:** A padded PyTorch implementation keeps output dimensions equal to input dimensions.
- **Validation:** Set5 and Set14 are combined for validation PSNR during training.
- **Patch creation:** OpenCV and `patchify` extract patches with a 32 x 32 patch size and stride of 14.
- **Training cost:** The tutorial uses 2500 epochs with a batch size of 128 rather than the paper's much larger training run.

The original tutorial reports approximately 32.425 dB PSNR on Set5 and 28.609 dB on Set14 after its reduced training run.

## Requirements

- Python 3.13 or newer
- PyTorch and torchvision
- Matplotlib
- NumPy
- Pillow
- patchify
- tqdm
- OpenCV

This repository declares its Python environment with `pyproject.toml` and `uv.lock`. Install the dependencies with:

```bash
uv sync
```

For Python 3.13 compatibility, the `uv` configuration overrides `patchify` 0.2.2's legacy `scikit-image` version constraint. The tutorial's patch extraction call was smoke-tested with the resolved version.

An NVIDIA GPU is recommended for training. CPU training is possible but will be considerably slower.

## Datasets

Download and prepare these benchmark datasets:

- **T91:** 91 training images
- **Set5:** 5 validation/test images
- **Set14:** 14 validation/test images

Place the datasets and generated files in the tutorial directory layout:

```text
SRCNN_implementation/
├── input/
│   ├── Set14/
│   ├── Set5/
│   ├── T91/
│   ├── t91_hr_patches/
│   ├── t91_lr_patches/
│   ├── test_bicubic_rgb_2x/
│   ├── test_hr/
│   ├── Set14.zip
│   ├── Set5.zip
│   └── T91.zip
├── outputs/
│   ├── valid_results/
│   ├── loss.png
│   ├── model_ckpt.pth
│   ├── model.pth
│   └── psnr.png
├── src/
│   ├── bicubic.py
│   ├── datasets.py
│   ├── patchify_image.py
│   ├── srcnn.py
│   ├── test.py
│   ├── train.py
│   └── utils.py
└── README.md
```

## Implementation Workflow

### 1. Create T91 training patches

The tutorial extracts 32 x 32 RGB patches with a stride of 14. For every high-resolution patch, it creates a 2x bicubic low-resolution patch:

1. Read each T91 image.
2. Extract 32 x 32 patches.
3. Save the original patches as high-resolution patches.
4. Downsample each patch to 16 x 16.
5. Upsample it back to 32 x 32 with bicubic interpolation.
6. Save the result as a low-resolution patch.

From the `src` directory, run:

```bash
cd src
python patchify_image.py
```

The tutorial produces 22,227 training patches. The exact count can vary because of the patch extraction library and image dimensions.

### 2. Prepare Set5 and Set14

Create 2x bicubic versions of the validation images:

```bash
cd src
python bicubic.py --path ../input/Set14/original ../input/Set5/original --scale-factor 2x
```

The script saves low-resolution images under `../input/test_bicubic_rgb_2x` and high-resolution images under `../input/test_hr`.

### 3. Train SRCNN

Train from scratch:

```bash
cd src
python train.py --epochs 2500
```

You can use fewer epochs while developing or testing:

```bash
python train.py --epochs 100
```

Training configuration used by the tutorial:

- Batch size: 128
- Learning rate: 0.001
- Optimizer: Adam
- Loss: Mean Squared Error
- Device: CUDA when available, otherwise CPU

Training saves:

- `outputs/model.pth`: model state dictionary
- `outputs/model_ckpt.pth`: checkpoint for resuming training
- `outputs/loss.png`: training and validation loss
- `outputs/psnr.png`: training and validation PSNR
- `outputs/valid_results/`: reconstructed validation images

### 4. Test the trained model

Run the test script from `src`:

```bash
python test.py
```

The script calculates separate test PSNR values for Set5 and Set14.

## PSNR

PSNR is computed as:

```text
PSNR = 20 * log10(MAX) - 10 * log10(MSE)
```

For normalized pixel values, `MAX` is 1.0. A higher PSNR indicates a smaller difference between the reconstructed and ground-truth images.

## Further Improvements

- Use General100 or other datasets for additional training data.
- Add learning-rate scheduling.
- Train for more iterations or optimize patch extraction.
- Compare SRCNN with bicubic and other interpolation baselines.
- Add checkpoint resume arguments and periodic validation.
- Support scale factors other than 2x.
- Add tests for datasets, PSNR, and model output dimensions.