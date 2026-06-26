<div align="center">

# 🌊 RDP-Net
### Reliability-aware Degradation Prior Parsing Network for Underwater Image Enhancement

<p>
  <img src="https://img.shields.io/badge/Python-3.8-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-1.11.0-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Platform-Ubuntu%2020.04-lightgrey.svg" alt="Ubuntu">
  <img src="https://img.shields.io/badge/Task-Underwater%20Image%20Enhancement-00a6d6.svg" alt="Task">
  <img src="https://img.shields.io/badge/Status-Code%20Released-brightgreen.svg" alt="Status">
</p>

<p>
  <b>Official implementation of</b><br>
  <i>RDP-Net: Reliability-aware Degradation Prior Parsing Network for Underwater Image Enhancement</i>
</p>

</div>

---

## 📌 Overview

RDP-Net is a two-stage underwater image enhancement framework designed to address complex underwater degradations, including color distortion, contrast degradation, and blurred structural details.

Different from methods that directly inject estimated degradation priors into the restoration network, RDP-Net treats the Reverse Medium Transmission (RMT) map as a weak but informative prior and performs reliability-aware prior parsing before restoration.

<p align="center">
  <img src="assets/framework.png" width="95%" alt="RDP-Net Framework">
</p>

---

## ✨ Highlights

- 🧭 **Reliability-aware prior parsing**  
  RDP-Net suppresses unreliable RMT responses and emphasizes reliable degradation cues.

- 🧩 **Soft degradation region modeling**  
  The proposed framework parses heterogeneous underwater degradations into multiple soft regions for region-adaptive restoration.

- 🔍 **Structure-consistent detail enhancement**  
  Fine structural details are refined while noise-sensitive high-frequency responses are suppressed.

- ⚡ **Practical testing pipeline**  
  A pretrained model and testing script are provided for quick evaluation.

---

## 🛠️ Environment

The project was tested under the following environment:

| Component | Version |
| :--- | :--- |
| OS | Ubuntu 20.04.1 |
| Python | 3.8 |
| PyTorch | 1.11.0 |

You may create a new environment as follows:

```bash
conda create -n rdpnet python=3.8 -y
conda activate rdpnet
```

Install the required dependencies according to your CUDA and PyTorch configuration.

---

## 📂 Repository Structure

```text
RDP-Net/
├── assets/
│   └── framework.png          # Framework illustration
├── README.md                  # Project documentation
├── RPD_Model.py               # Network architecture
├── Model_test.py              # Testing script
├── best_psnr.pth              # Pretrained model
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Prepare testing data

Please organize the testing images as follows:

```text
datasets/
├── input/                     # Degraded underwater images
├── rmt/                       # Corresponding RMT maps
└── reference/                 # Ground-truth reference images
```

### 2. Download / place pretrained model

The pretrained model is provided as:

```text
best_psnr.pth
```

Please place it in the root directory of this repository, or modify the `--model_path` argument accordingly.

### 3. Run testing

```bash
python Model_test.py \
  --input_dir1 ./datasets/input \
  --input_dir2 ./datasets/rmt \
  --ref_dir ./datasets/reference \
  --model_path ./best_psnr.pth \
  --save_dir ./results
```

The enhanced results will be saved in:

```text
results/
```

---

## 📊 Results

More quantitative and qualitative results will be released after the paper is published.

---

## 🏋️ Training

Training code and dataset preparation instructions will be released after publication.

---

## 📝 Citation

If this repository is helpful to your research, please consider citing our work.

```bibtex

```

The official citation information will be updated after the paper is published.

---

## 📬 Contact

For questions or discussions, please feel free to open an issue in this repository.

---

## 📄 License

The license will be updated after the paper is published.
