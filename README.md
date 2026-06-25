# RDP-Net: Reliability-aware Degradation Prior Parsing Network for Underwater Image Enhancement

The PyTorch implementation of **"RDP-Net: Reliability-aware Degradation Prior Parsing Network for Underwater Image Enhancement"**.

![RDP-Net framework](assets/framework.png)

## Introduction

In this project, we use Ubuntu 20.04.1, Python 3.8, PyTorch 1.11.0 and one NVIDIA RTX A6000 GPU.

More details will be released after the paper is published.

## Running

### Testing

The pretrained model is provided as [best_psnr.pth](best_psnr.pth).

Check the model and image paths in `Model_test.py`, or run:

```bash
python Model_test.py \
  --input_dir1 ./datasets/input \
  --input_dir2 ./datasets/rmt \
  --ref_dir ./datasets/reference \
  --model_path ./best_psnr.pth \
  --save_dir ./results
```

### Training

Training code and dataset preparation instructions will be released after publication.

## Citation

Citation information will be updated after the paper is published.
