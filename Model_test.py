#!/usr/bin/env python3

import os
import glob
import argparse
import time
import csv
import random
import importlib
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

import cv2
from scipy.ndimage import convolve as nd_convolve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_pil_image

# Try torchmetrics first; otherwise fall back to skimage.
try:
    from torchmetrics.functional import structural_similarity_index_measure, peak_signal_noise_ratio
    _HAS_TORCHMETRICS = True
except Exception:
    _HAS_TORCHMETRICS = False
    from skimage.metrics import structural_similarity as sk_ssim
    from skimage.metrics import peak_signal_noise_ratio as sk_psnr

# Optional CIE metrics.
# Make sure utils.py is in PYTHONPATH or same folder if you want CIE94 / CIEDE2000.
try:
    from utils import CIEDE2000, CIE94
    _HAS_CIE = True
except Exception:
    CIEDE2000 = None
    CIE94 = None
    _HAS_CIE = False


# ============================================================
# Dataset
# ============================================================
IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.JPEG")


def pil_to_tensor(img: Image.Image, resize_size: Tuple[int, int]) -> torch.Tensor:
    """
    PIL Image -> Tensor in [0,1].
    RGB image returns shape=(3,H,W), grayscale image returns shape=(1,H,W).
    """
    img = img.resize(resize_size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class PairedImageDataset(Dataset):

    def __init__(self, input_dir: str, rmt_dir: str, ref_dir: str, img_size: int = 256):
        super().__init__()
        self.input_dir = input_dir
        self.rmt_dir = rmt_dir
        self.ref_dir = ref_dir
        self.img_size = img_size
        self.resize_size = (img_size, img_size)

        def list_images(d: str) -> List[str]:
            files = []
            for ext in IMG_EXTS:
                files.extend(glob.glob(os.path.join(d, ext)))
            return sorted(files)

        self.input_files = list_images(input_dir)
        self.rmt_files = list_images(rmt_dir)
        self.ref_files = list_images(ref_dir)

        if not (len(self.input_files) == len(self.rmt_files) == len(self.ref_files)):
            raise ValueError(
                "三个文件夹的图片数量必须相同: "
                f"input={len(self.input_files)}, rmt={len(self.rmt_files)}, ref={len(self.ref_files)}"
            )

        if len(self.input_files) == 0:
            raise ValueError("测试集为空，请检查 input_dir / rmt_dir / ref_dir。")

    def __len__(self) -> int:
        return len(self.input_files)

    def __getitem__(self, idx: int):
        img_path = self.input_files[idx]
        rmt_path = self.rmt_files[idx]
        ref_path = self.ref_files[idx]

        img = Image.open(img_path).convert("RGB")
        rmt = Image.open(rmt_path).convert("L")
        ref = Image.open(ref_path).convert("RGB")

        img_t = pil_to_tensor(img, self.resize_size)
        rmt_t = pil_to_tensor(rmt, self.resize_size)
        ref_t = pil_to_tensor(ref, self.resize_size)

        names = (
            os.path.basename(img_path),
            os.path.basename(rmt_path),
            os.path.basename(ref_path),
        )
        return img_t, rmt_t, ref_t, names


# ============================================================
# Directory helpers
# ============================================================
def create_run_dir(base_dir: str) -> str:
    os.makedirs(base_dir, exist_ok=True)
    existing = [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d)) and d.isdigit()
    ]
    run_id = 0 if len(existing) == 0 else max(int(x) for x in existing) + 1
    run_dir = os.path.join(base_dir, str(run_id))
    os.makedirs(run_dir, exist_ok=False)
    os.makedirs(os.path.join(run_dir, "enhanced"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "comparison"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "coarse"), exist_ok=True)
    return run_dir


# ============================================================
# Metrics
# ============================================================
mse_loss_fn = nn.MSELoss(reduction="mean")


def compute_mse(t1: torch.Tensor, t2: torch.Tensor) -> float:
    if t1.dim() == 4:
        t1 = t1.squeeze(0)
    if t2.dim() == 4:
        t2 = t2.squeeze(0)
    return float(mse_loss_fn(t1, t2).item())


def compute_psnr(t1: torch.Tensor, t2: torch.Tensor) -> float:
    if _HAS_TORCHMETRICS:
        t1b = t1.unsqueeze(0) if t1.dim() == 3 else t1
        t2b = t2.unsqueeze(0) if t2.dim() == 3 else t2
        return float(peak_signal_noise_ratio(t1b, t2b, data_range=1.0).item())
    else:
        a = t1.detach().cpu()
        b = t2.detach().cpu()
        if a.dim() == 4:
            a = a.squeeze(0)
        if b.dim() == 4:
            b = b.squeeze(0)
        a = np.transpose(a.numpy(), (1, 2, 0))
        b = np.transpose(b.numpy(), (1, 2, 0))
        return float(sk_psnr(a, b, data_range=1.0))


def compute_ssim(t1: torch.Tensor, t2: torch.Tensor) -> float:
    if _HAS_TORCHMETRICS:
        t1b = t1.unsqueeze(0) if t1.dim() == 3 else t1
        t2b = t2.unsqueeze(0) if t2.dim() == 3 else t2
        return float(structural_similarity_index_measure(t1b, t2b, data_range=1.0).item())
    else:
        a = t1.detach().cpu()
        b = t2.detach().cpu()
        if a.dim() == 4:
            a = a.squeeze(0)
        if b.dim() == 4:
            b = b.squeeze(0)
        a = np.transpose(a.numpy(), (1, 2, 0))
        b = np.transpose(b.numpy(), (1, 2, 0))
        try:
            return float(sk_ssim(a, b, data_range=1.0, channel_axis=-1))
        except TypeError:
            return float(sk_ssim(a, b, data_range=1.0, multichannel=True))


def compute_uciqe(bgr_img: np.ndarray):
    if bgr_img is None:
        return None, None, None, None
    img = bgr_img.copy()
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    except Exception:
        return None, None, None, None

    H, S, V = cv2.split(hsv)
    delta = float(np.std(H)) / 180.0
    mu = float(np.mean(S)) / 255.0

    n, m = V.shape
    number = int(np.floor(n * m / 100.0))
    number = max(1, number)

    v = (V.flatten().astype(np.float64)) / 255.0
    v_sorted = np.sort(v)
    bottom = float(np.mean(v_sorted[:number]))
    top = float(np.mean(v_sorted[-number:]))
    conl = top - bottom

    uciqe = 0.4680 * delta + 0.2745 * conl + 0.2576 * mu
    return delta, conl, mu, float(uciqe)


def UICM(img: np.ndarray) -> float:
    imgd = np.double(img)
    R = imgd[:, :, 0]
    G = imgd[:, :, 1]
    B = imgd[:, :, 2]

    RG = (R - G).flatten()
    YB = ((R + G) / 2 - B).flatten()
    K = RG.size
    if K == 0:
        return 0.0

    alphaL = 0.1
    alphaR = 0.1
    start = int(np.floor(alphaL * K))
    end = int(np.ceil(K * (1 - alphaR)))
    if end <= start:
        start, end = 0, K

    RG1 = np.sort(RG)[start:end]
    YB1 = np.sort(YB)[start:end]

    N = max(1, RG1.size)
    meanRG = np.sum(RG1) / N
    deltaRG = np.sqrt(np.sum((RG1 - meanRG) ** 2) / N)

    N2 = max(1, YB1.size)
    meanYB = np.sum(YB1) / N2
    deltaYB = np.sqrt(np.sum((YB1 - meanYB) ** 2) / N2)

    uicm = -0.0268 * np.sqrt(meanRG ** 2 + meanYB ** 2) + 0.1586 * np.sqrt(deltaRG ** 2 + deltaYB ** 2)
    return float(uicm)


def UISM(img: np.ndarray) -> float:
    imgd = np.double(img)
    Ir = imgd[:, :, 0]
    Ig = imgd[:, :, 1]
    Ib = imgd[:, :, 2]

    hx = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
    hy = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])

    SobelR = np.abs(nd_convolve(Ir, hx, mode="reflect") + nd_convolve(Ir, hy, mode="reflect"))
    SobelG = np.abs(nd_convolve(Ig, hx, mode="reflect") + nd_convolve(Ig, hy, mode="reflect"))
    SobelB = np.abs(nd_convolve(Ib, hx, mode="reflect") + nd_convolve(Ib, hy, mode="reflect"))

    patchsz = 5
    m, n = Ir.shape
    if m % patchsz != 0 or n % patchsz != 0:
        new_m = m - (m % patchsz) + patchsz
        new_n = n - (n % patchsz) + patchsz
        SobelR = cv2.resize(SobelR, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        SobelG = cv2.resize(SobelG, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        SobelB = cv2.resize(SobelB, (new_n, new_m), interpolation=cv2.INTER_LINEAR)

    m2, n2 = SobelR.shape
    k1 = max(1, m2 // patchsz)
    k2 = max(1, n2 // patchsz)

    EMER, EMEG, EMEB = 0.0, 0.0, 0.0
    for i in range(0, m2, patchsz):
        for j in range(0, n2, patchsz):
            imR = SobelR[i:i + patchsz, j:j + patchsz]
            if imR.size > 0 and np.max(imR) != 0 and np.min(imR) != 0:
                EMER += np.log(np.max(imR) / np.min(imR))
            imG = SobelG[i:i + patchsz, j:j + patchsz]
            if imG.size > 0 and np.max(imG) != 0 and np.min(imG) != 0:
                EMEG += np.log(np.max(imG) / np.min(imG))
            imB = SobelB[i:i + patchsz, j:j + patchsz]
            if imB.size > 0 and np.max(imB) != 0 and np.min(imB) != 0:
                EMEB += np.log(np.max(imB) / np.min(imB))

    EMER = 2.0 / (k1 * k2) * np.abs(EMER)
    EMEG = 2.0 / (k1 * k2) * np.abs(EMEG)
    EMEB = 2.0 / (k1 * k2) * np.abs(EMEB)

    lambdaR, lambdaG, lambdaB = 0.299, 0.587, 0.114
    uism = lambdaR * EMER + lambdaG * EMEG + lambdaB * EMEB
    return float(uism)


def UIConM(img: np.ndarray) -> float:
    imgd = np.double(img)
    R = imgd[:, :, 0]
    G = imgd[:, :, 1]
    B = imgd[:, :, 2]

    patchsz = 5
    m, n = R.shape
    if m % patchsz != 0 or n % patchsz != 0:
        new_m = m - (m % patchsz) + patchsz
        new_n = n - (n % patchsz) + patchsz
        R = cv2.resize(R, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        G = cv2.resize(G, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        B = cv2.resize(B, (new_n, new_m), interpolation=cv2.INTER_LINEAR)

    m2, n2 = R.shape
    k1 = max(1, m2 // patchsz)
    k2 = max(1, n2 // patchsz)

    AMEER, AMEEG, AMEEB = 0.0, 0.0, 0.0
    for i in range(0, m2, patchsz):
        for j in range(0, n2, patchsz):
            imR = R[i:i + patchsz, j:j + patchsz]
            Max, Min = np.max(imR), np.min(imR)
            if (Max != 0 or Min != 0) and Max != Min:
                val = (Max - Min) / (Max + Min)
                AMEER += np.log(val) * val

            imG = G[i:i + patchsz, j:j + patchsz]
            Max, Min = np.max(imG), np.min(imG)
            if (Max != 0 or Min != 0) and Max != Min:
                val = (Max - Min) / (Max + Min)
                AMEEG += np.log(val) * val

            imB = B[i:i + patchsz, j:j + patchsz]
            Max, Min = np.max(imB), np.min(imB)
            if (Max != 0 or Min != 0) and Max != Min:
                val = (Max - Min) / (Max + Min)
                AMEEB += np.log(val) * val

    AMEER = 1.0 / (k1 * k2) * np.abs(AMEER)
    AMEEG = 1.0 / (k1 * k2) * np.abs(AMEEG)
    AMEEB = 1.0 / (k1 * k2) * np.abs(AMEEB)

    uiconm = AMEER + AMEEG + AMEEB
    return float(uiconm)


def UIQM(image: np.ndarray, c1: float = 0.0282, c2: float = 0.2953, c3: float = 3.5753) -> float:
    uicm = UICM(image)
    uism = UISM(image)
    uiconm = UIConM(image)
    return float(c1 * uicm + c2 * uism + c3 * uiconm)


def compute_uiqm(bgr_img: np.ndarray) -> Optional[float]:
    if bgr_img is None:
        return None
    try:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        return UIQM(rgb)
    except Exception as e:
        print(f"Warning: UIQM calc failed: {e}")
        return None


def tensor_to_bgr_uint8(t: torch.Tensor) -> Optional[np.ndarray]:
    if t is None:
        return None
    tt = t.detach().cpu()
    if tt.dim() == 4:
        tt = tt.squeeze(0)
    arr = np.transpose(tt.numpy(), (1, 2, 0))
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    try:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        bgr = arr
    return bgr


def compute_mean_cie_metrics_from_bgr(
    bgr_out: np.ndarray,
    bgr_ref: np.ndarray,
    cie_stride: int = 1,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Convert BGR uint8 -> Lab and compute mean CIE94 / CIEDE2000 over pixels.

    cie_stride:
        1 means use all pixels.
        Larger values can accelerate CIE evaluation by sub-sampling pixels.
    """
    if not _HAS_CIE:
        return None, None
    if bgr_out is None or bgr_ref is None:
        return None, None

    try:
        if bgr_out.shape[:2] != bgr_ref.shape[:2]:
            bgr_ref = cv2.resize(
                bgr_ref,
                (bgr_out.shape[1], bgr_out.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        lab_out = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2LAB).astype(np.float64)
        lab_ref = cv2.cvtColor(bgr_ref, cv2.COLOR_BGR2LAB).astype(np.float64)

        L1 = lab_out[..., 0] * (100.0 / 255.0)
        a1 = lab_out[..., 1] - 128.0
        b1 = lab_out[..., 2] - 128.0

        L2 = lab_ref[..., 0] * (100.0 / 255.0)
        a2 = lab_ref[..., 1] - 128.0
        b2 = lab_ref[..., 2] - 128.0

        pts1 = np.stack([L1.flatten(), a1.flatten(), b1.flatten()], axis=1)
        pts2 = np.stack([L2.flatten(), a2.flatten(), b2.flatten()], axis=1)

        stride = max(1, int(cie_stride))
        if stride > 1:
            pts1 = pts1[::stride]
            pts2 = pts2[::stride]

        N = pts1.shape[0]
        if N == 0:
            return None, None

        dE94_vals = np.zeros(N, dtype=np.float64)
        dE00_vals = np.zeros(N, dtype=np.float64)

        for i in range(N):
            p1 = (float(pts1[i, 0]), float(pts1[i, 1]), float(pts1[i, 2]))
            p2 = (float(pts2[i, 0]), float(pts2[i, 1]), float(pts2[i, 2]))

            try:
                dE94_vals[i] = float(CIE94(p1, p2))
            except Exception:
                dE94_vals[i] = float(np.linalg.norm(pts1[i] - pts2[i]))

            try:
                dE00_vals[i] = float(CIEDE2000(p1, p2))
            except Exception:
                dE00_vals[i] = dE94_vals[i]

        return float(np.mean(dE94_vals)), float(np.mean(dE00_vals))

    except Exception as e:
        print(f"Warning: CIE metrics calc failed: {e}")
        return None, None


# ============================================================
# Model loading
# ============================================================
def strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str = "module.") -> Dict[str, torch.Tensor]:
    keys = list(state_dict.keys())
    if not any(k.startswith(prefix) for k in keys):
        return state_dict
    new_state = {}
    for k, v in state_dict.items():
        new_state[k[len(prefix):] if k.startswith(prefix) else k] = v
    return new_state


def load_model_class(model_module: str):
    module = importlib.import_module(model_module)
    if not hasattr(module, "FullModel"):
        raise AttributeError(f"Module {model_module} does not contain FullModel.")
    return getattr(module, "FullModel")


def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
    return ckpt


def build_model_from_args_and_ckpt(args, ckpt, device: torch.device):
    FullModel = load_model_class(args.model_module)

    saved_args = {}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("args", None), dict) and args.use_ckpt_args:
        saved_args = ckpt["args"]

    def get_arg(name: str):
        return saved_args.get(name, getattr(args, name))

    model_kwargs = {
        "base_ch": int(get_arg("base_ch")),
        "num_regions": int(get_arg("num_regions")),
        "embed_dim": int(get_arg("embed_dim")),
        "num_heads": int(get_arg("num_heads")),
        "fine_ch1": int(get_arg("fine_ch1")),
        "fine_ch2": int(get_arg("fine_ch2")),
    }

    print("Model module:", args.model_module)
    print("Model kwargs:", model_kwargs)
    if saved_args:
        print("Using model configuration saved in checkpoint args.")

    model = FullModel(**model_kwargs).to(device)
    return model


def load_checkpoint_to_model(model: nn.Module, ckpt, strict: bool = True) -> None:
    sd = extract_state_dict(ckpt)
    if not isinstance(sd, dict):
        raise RuntimeError("Checkpoint does not contain a valid state_dict.")

    try:
        model.load_state_dict(sd, strict=strict)
        print("Loaded checkpoint with direct state_dict.")
        return
    except Exception as e1:
        print("Direct load failed, trying to strip common prefixes...")
        sd2 = strip_prefix_if_present(sd, prefix="module.")

        try:
            model.load_state_dict(sd2, strict=strict)
            print("Loaded checkpoint after stripping 'module.' prefix.")
            return
        except Exception as e2:
            if strict:
                print("Strict load failed. Trying strict=False as fallback...")
                missing, unexpected = model.load_state_dict(sd2, strict=False)
                print("Loaded checkpoint with strict=False.")
                print("Missing keys:", missing)
                print("Unexpected keys:", unexpected)
                return

            raise RuntimeError(
                "Failed to load checkpoint into FullModel.\n"
                f"Direct error: {e1}\n"
                f"Prefix-stripped error: {e2}"
            )


# ============================================================
# Timing
# ============================================================
def warmup_model(model: nn.Module, device: torch.device, img_size: int, batch_size: int, warmup_iters: int, amp: bool):
    if warmup_iters <= 0:
        return
    model.eval()

    dummy_img = torch.rand(batch_size, 3, img_size, img_size, device=device)
    dummy_rmt = torch.rand(batch_size, 1, img_size, img_size, device=device)

    with torch.inference_mode():
        for _ in range(warmup_iters):
            with torch.cuda.amp.autocast(enabled=(amp and device.type == "cuda")):
                _ = model(dummy_img, dummy_rmt)

    if device.type == "cuda":
        torch.cuda.synchronize()


def timed_forward(
    model: nn.Module,
    img: torch.Tensor,
    rmt: torch.Tensor,
    device: torch.device,
    amp: bool,
):
    """
    Measure only model forward time.
    Metric calculation, clamp, image saving and visualization are not included.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        starter.record()
        with torch.cuda.amp.autocast(enabled=amp):
            final, coarse_out, fine_out = model(img, rmt)
        ender.record()

        torch.cuda.synchronize()
        elapsed_sec = starter.elapsed_time(ender) / 1000.0
    else:
        t0 = time.perf_counter()
        final, coarse_out, fine_out = model(img, rmt)
        elapsed_sec = time.perf_counter() - t0

    return final, coarse_out, fine_out, elapsed_sec


# ============================================================
# Testing
# ============================================================
def get_batched_name(names, field_idx: int, item_idx: int) -> str:
    item = names[field_idx]
    if isinstance(item, (list, tuple)):
        name = item[item_idx]
    else:
        name = item
    if isinstance(name, bytes):
        name = name.decode("utf-8")
    return str(name)


def safe_mean(metrics_list: List[Dict], key: str) -> float:
    vals = [m[key] for m in metrics_list if m.get(key) is not None]
    if len(vals) == 0:
        return 0.0
    arr = np.array(vals, dtype=float)
    return float(np.nanmean(arr))


def test(args) -> None:
    if torch.cuda.is_available() and not args.no_cuda:
        if args.gpu_id >= torch.cuda.device_count():
            print(f"Warning: 指定 gpu_id={args.gpu_id} 不存在，自动使用 cuda:0")
            device = torch.device("cuda:0")
        else:
            device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cpu")

    print("Using device:", device)
    torch.backends.cudnn.benchmark = True

    dataset = PairedImageDataset(
        input_dir=args.input_dir1,
        rmt_dir=args.input_dir2,
        ref_dir=args.ref_dir,
        img_size=args.img_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    if not os.path.isfile(args.model_path):
        raise ValueError(f"model_path 不存在: {args.model_path}")

    ckpt = torch.load(args.model_path, map_location=device)
    model = build_model_from_args_and_ckpt(args, ckpt, device)
    load_checkpoint_to_model(model, ckpt, strict=not args.non_strict)
    model.eval()

    if not _HAS_CIE:
        print("Warning: utils.CIE94 / utils.CIEDE2000 not found. CIE metrics will be written as NaN.")

    run_dir = create_run_dir(args.save_dir)
    enhanced_dir = os.path.join(run_dir, "enhanced")
    comparison_dir = os.path.join(run_dir, "comparison")
    coarse_dir = os.path.join(run_dir, "coarse")

    print("Results will be saved to:", run_dir)

    warmup_model(
        model=model,
        device=device,
        img_size=args.img_size,
        batch_size=max(1, args.batch_size),
        warmup_iters=args.warmup_iters,
        amp=args.amp,
    )

    metrics_list = []
    inference_time_total = 0.0
    inference_image_count = 0

    total_start_time = time.time()

    with torch.inference_mode():
        pbar = tqdm(loader, desc="Testing")
        for batch_idx, (img, rmt, ref, names) in enumerate(pbar):
            img = img.to(device, non_blocking=True)
            rmt = rmt.to(device, non_blocking=True)
            ref = ref.to(device, non_blocking=True)

            # FullModel still uses rmt for CoarseNet/RADP-GM.
            # SC-PDC Fine-Net itself does not directly use RMT.
            final, coarse_out, fine_out, forward_time = timed_forward(
                model=model,
                img=img,
                rmt=rmt,
                device=device,
                amp=args.amp,
            )

            bs = img.size(0)
            inference_time_total += forward_time
            inference_image_count += bs

            # Everything below is NOT counted in inference time.
            final = final.clamp(0.0, 1.0)
            coarse_out = coarse_out.clamp(0.0, 1.0)

            for i in range(bs):
                out_i = final[i].detach().cpu()
                coarse_i = coarse_out[i].detach().cpu()
                ref_i = ref[i].detach().cpu()
                img_i = img[i].detach().cpu()
                rmt_i = rmt[i].detach().cpu()

                ref_name = get_batched_name(names, field_idx=2, item_idx=i)
                stem, ext = os.path.splitext(ref_name)
                if ext == "":
                    ref_name = stem + ".png"

                enhanced_path = os.path.join(enhanced_dir, ref_name)
                coarse_path = os.path.join(coarse_dir, ref_name)
                comparison_path = os.path.join(comparison_dir, ref_name)

                pil_out = to_pil_image(out_i)
                pil_out.save(enhanced_path)

                pil_coarse = to_pil_image(coarse_i)
                pil_coarse.save(coarse_path)

                pil_ref = to_pil_image(ref_i)
                pil_input = to_pil_image(img_i)
                pil_rmt = to_pil_image(rmt_i)

                w, h = pil_ref.size
                pil_input = pil_input.resize((w, h))
                pil_rmt = pil_rmt.convert("RGB").resize((w, h))
                pil_coarse = pil_coarse.resize((w, h))
                pil_out = pil_out.resize((w, h))

                # comparison: Input | RMT | Coarse | Final | GT
                comp = Image.new("RGB", (w * 5, h))
                comp.paste(pil_input, (0, 0))
                comp.paste(pil_rmt, (w, 0))
                comp.paste(pil_coarse, (w * 2, 0))
                comp.paste(pil_out, (w * 3, 0))
                comp.paste(pil_ref, (w * 4, 0))
                comp.save(comparison_path)

                try:
                    mse_val = compute_mse(out_i, ref_i)
                except Exception as e:
                    print(f"Warning: MSE calc failed for {ref_name}: {e}")
                    mse_val = None

                try:
                    psnr_val = compute_psnr(out_i, ref_i)
                except Exception as e:
                    print(f"Warning: PSNR calc failed for {ref_name}: {e}")
                    psnr_val = None

                try:
                    ssim_val = compute_ssim(out_i, ref_i)
                except Exception as e:
                    print(f"Warning: SSIM calc failed for {ref_name}: {e}")
                    ssim_val = None

                bgr_out = tensor_to_bgr_uint8(out_i)
                bgr_ref = tensor_to_bgr_uint8(ref_i)

                try:
                    _, _, _, uciqe_val = compute_uciqe(bgr_out)
                except Exception as e:
                    print(f"Warning: UCIQE calc failed for {ref_name}: {e}")
                    uciqe_val = None

                try:
                    uiqm_val = compute_uiqm(bgr_out)
                except Exception as e:
                    print(f"Warning: UIQM calc failed for {ref_name}: {e}")
                    uiqm_val = None

                try:
                    dE94_mean, dE00_mean = compute_mean_cie_metrics_from_bgr(
                        bgr_out,
                        bgr_ref,
                        cie_stride=args.cie_stride,
                    )
                except Exception as e:
                    print(f"Warning: CIE metrics failed for {ref_name}: {e}")
                    dE94_mean, dE00_mean = None, None

                metrics_list.append({
                    "filename": ref_name,
                    "mse": mse_val,
                    "psnr": psnr_val,
                    "ssim": ssim_val,
                    "uciqe": uciqe_val,
                    "uiqm": uiqm_val,
                    "dE94": dE94_mean,
                    "dE00": dE00_mean,
                })

                ppost = {"last": ref_name}
                if psnr_val is not None:
                    ppost["PSNR"] = f"{psnr_val:.2f}"
                if ssim_val is not None:
                    ppost["SSIM"] = f"{ssim_val:.4f}"
                if uciqe_val is not None:
                    ppost["UCIQE"] = f"{uciqe_val:.4f}"
                if uiqm_val is not None:
                    ppost["UIQM"] = f"{uiqm_val:.4f}"
                if dE00_mean is not None:
                    ppost["dE00"] = f"{dE00_mean:.3f}"
                if dE94_mean is not None:
                    ppost["dE94"] = f"{dE94_mean:.3f}"
                ppost["infer_ms/img"] = f"{(forward_time / bs) * 1000:.2f}"
                pbar.set_postfix(ppost)

    # Average metrics.
    mse_mean = safe_mean(metrics_list, "mse")
    psnr_mean = safe_mean(metrics_list, "psnr")
    ssim_mean = safe_mean(metrics_list, "ssim")
    uciqe_mean = safe_mean(metrics_list, "uciqe")
    uiqm_mean = safe_mean(metrics_list, "uiqm")
    dE94_mean_avg = safe_mean(metrics_list, "dE94")
    dE00_mean_avg = safe_mean(metrics_list, "dE00")

    if inference_image_count > 0:
        avg_infer_time = inference_time_total / inference_image_count
        avg_fps = 1.0 / avg_infer_time if avg_infer_time > 0 else 0.0
    else:
        avg_infer_time = 0.0
        avg_fps = 0.0

    # Save metrics.
    metrics_txt = os.path.join(run_dir, "metrics.txt")
    with open(metrics_txt, "w", encoding="utf-8") as f:
        f.write("Filename\tMSE\tPSNR(dB)\tSSIM\tUCIQE\tUIQM\tCIE94\tCIEDE2000\n")
        for m in metrics_list:
            f.write(
                f"{m['filename']}\t"
                f"{(m['mse'] if m['mse'] is not None else float('nan')):.6e}\t"
                f"{(m['psnr'] if m['psnr'] is not None else float('nan')):.4f}\t"
                f"{(m['ssim'] if m['ssim'] is not None else float('nan')):.6f}\t"
                f"{(m['uciqe'] if m['uciqe'] is not None else float('nan')):.6f}\t"
                f"{(m['uiqm'] if m['uiqm'] is not None else float('nan')):.6f}\t"
                f"{(m['dE94'] if m['dE94'] is not None else float('nan')):.6f}\t"
                f"{(m['dE00'] if m['dE00'] is not None else float('nan')):.6f}\n"
            )

        f.write("\n")
        f.write(f"Average MSE: {mse_mean:.6e}\n")
        f.write(f"Average PSNR: {psnr_mean:.4f} dB\n")
        f.write(f"Average SSIM: {ssim_mean:.6f}\n")
        f.write(f"Average UCIQE: {uciqe_mean:.6f}\n")
        f.write(f"Average UIQM: {uiqm_mean:.6f}\n")
        f.write(f"Average CIE94 (mean per-pixel): {dE94_mean_avg:.6f}\n")
        f.write(f"Average CIEDE2000 (mean per-pixel): {dE00_mean_avg:.6f}\n")
        f.write("\n")
        f.write("Inference timing only includes model forward time.\n")
        f.write("Metric calculation, image saving and comparison visualization are excluded.\n")
        f.write(f"Total forward inference time: {inference_time_total:.6f} s\n")
        f.write(f"Number of tested images: {inference_image_count}\n")
        f.write(f"Average inference time: {avg_infer_time * 1000.0:.4f} ms/image\n")
        f.write(f"Average inference FPS: {avg_fps:.4f} images/s\n")

    csv_path = os.path.join(run_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "Filename",
            "MSE",
            "PSNR(dB)",
            "SSIM",
            "UCIQE",
            "UIQM",
            "CIE94_mean",
            "CIEDE2000_mean",
        ])
        for m in metrics_list:
            writer.writerow([
                m["filename"],
                (m["mse"] if m["mse"] is not None else ""),
                (m["psnr"] if m["psnr"] is not None else ""),
                (m["ssim"] if m["ssim"] is not None else ""),
                (m["uciqe"] if m["uciqe"] is not None else ""),
                (m["uiqm"] if m["uiqm"] is not None else ""),
                (m["dE94"] if m["dE94"] is not None else ""),
                (m["dE00"] if m["dE00"] is not None else ""),
            ])
        writer.writerow([])
        writer.writerow([
            "Average",
            mse_mean,
            psnr_mean,
            ssim_mean,
            uciqe_mean,
            uiqm_mean,
            dE94_mean_avg,
            dE00_mean_avg,
        ])

    total_elapsed = time.time() - total_start_time

    print("\nTesting finished.")
    print(f"Saved results to: {run_dir}")
    print(f"Average PSNR: {psnr_mean:.4f} dB")
    print(f"Average SSIM: {ssim_mean:.6f}")
    print(f"Average MSE: {mse_mean:.6e}")
    print(f"Average UCIQE: {uciqe_mean:.6f}")
    print(f"Average UIQM: {uiqm_mean:.6f}")
    print(f"Average CIE94 (mean per-pixel): {dE94_mean_avg:.6f}")
    print(f"Average CIEDE2000 (mean per-pixel): {dE00_mean_avg:.6f}")

    print("\nInference speed evaluation:")
    print("  Timing scope       : model forward only")
    print("  Excluded           : metrics, image saving, comparison visualization")
    print(f"  Total forward time : {inference_time_total:.6f} s")
    print(f"  Tested images      : {inference_image_count}")
    print(f"  Avg time / image   : {avg_infer_time * 1000.0:.4f} ms")
    print(f"  FPS                : {avg_fps:.4f}")

    print(f"\nTotal script elapsed time including metrics and saving: {total_elapsed:.1f}s")


# ============================================================
# Args
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Test Full RADP-Net with SC-PDC Fine-Net")

    parser.add_argument(
        "--input_dir1",
        type=str,
        default="",
        help="退化输入图像文件夹",
    )
    parser.add_argument(
        "--input_dir2",
        "--rmt_dir",
        dest="input_dir2",
        type=str,
        default="",
        help="RMT 图文件夹。注意：RMT 只用于 CoarseNet/RADP-GM，SC-PDC Fine-Net 不直接使用 RMT。",
    )
    parser.add_argument(
        "--ref_dir",
        type=str,
        default="",
        help="GT/reference 图像文件夹",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="",
        help="FullModel 权重路径，例如 stage2_sc_pdc/0/best_models/best_psnr.pth",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="测试结果保存根目录",
    )

    # Model import and config.
    parser.add_argument(
        "--model_module",
        type=str,
        default="RPD_Model",
        help="网络代码文件名，不带 .py。例如 RPD_Model",
    )
    parser.add_argument("--use_ckpt_args", action="store_true", default=True, help="优先使用 checkpoint 中保存的模型参数配置")
    parser.add_argument("--non_strict", action="store_true", help="使用 strict=False 加载权重")
    # Fallback model config when checkpoint has no args.
    parser.add_argument("--base_ch", type=int, default=48)
    parser.add_argument("--num_regions", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--fine_ch1", type=int, default=128)
    parser.add_argument("--fine_ch2", type=int, default=256)

    # Runtime.
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=1, help="使用的 GPU 编号，默认 cuda:1；若不存在自动回退到 cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="启用混合精度推理")
    parser.add_argument("--warmup_iters", type=int, default=10, help="推理测速前预热次数，不计入最终时间")

    # CIE metric speed control.
    parser.add_argument(
        "--cie_stride",
        type=int,
        default=1,
        help="CIE94/CIEDE2000 像素采样间隔。1 表示全像素计算；数值越大越快但越近似。",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.isdir(args.input_dir1):
        raise ValueError(f"input_dir1 不存在: {args.input_dir1}")
    if not os.path.isdir(args.input_dir2):
        raise ValueError(f"input_dir2/rmt_dir 不存在: {args.input_dir2}")
    if not os.path.isdir(args.ref_dir):
        raise ValueError(f"ref_dir 不存在: {args.ref_dir}")
    if not os.path.isfile(args.model_path):
        raise ValueError(f"model_path 不存在: {args.model_path}")
    if args.img_size % 4 != 0:
        print("Warning: img_size 建议能被 4 整除，以适配 CoarseNet 的两次下采样。")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not args.no_cuda:
        torch.cuda.manual_seed_all(args.seed)

    test(args)
