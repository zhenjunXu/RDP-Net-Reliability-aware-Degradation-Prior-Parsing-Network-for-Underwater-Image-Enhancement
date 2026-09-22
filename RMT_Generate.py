import os
from pathlib import Path
from tqdm import tqdm

import cv2
import numpy as np
import torch
import torch.nn.functional as F


IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def robust_percentile_normalize(x, low=1.0, high=99.0, eps=1e-6):
    x = x.astype(np.float32)
    lo = np.percentile(x, low)
    hi = np.percentile(x, high)

    if hi - lo < eps:
        return np.clip(x, 0.0, 1.0)

    x = (x - lo) / (hi - lo + eps)
    x = np.clip(x, 0.0, 1.0)
    return x


def estimate_background_light_topk(img_t, gray, top_percent=0.001):
    _, _, H, W = gray.shape
    num_pixels = H * W
    k = max(1, int(num_pixels * top_percent))

    gray_flat = gray.view(-1)
    _, indices = torch.topk(gray_flat, k=k, largest=True, sorted=False)

    img_flat = img_t.view(3, -1)
    A = img_flat[:, indices].mean(dim=1)

    A = torch.clamp(A, 1e-3, 1.0 - 1e-3)

    return A


def calculate_gdcp_transmission_gpu(
    img_bgr,
    window_size=15,
    device=None,
    downscale=None,
    top_percent=0.001
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if img_bgr.dtype != np.float32:
        img = img_bgr.astype(np.float32) / 255.0
    else:
        img = img_bgr.copy()
        if img.max() > 1.0:
            img = img / 255.0

    img = np.clip(img, 0.0, 1.0)
    H0, W0 = img.shape[:2]

    if downscale is not None and downscale > 1:
        H = max(1, H0 // downscale)
        W = max(1, W0 // downscale)
        img_small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    else:
        img_small = img
        H, W = img_small.shape[:2]

    # BGR: (H,W,3) -> (1,3,H,W)
    img_t = torch.from_numpy(img_small.transpose(2, 0, 1)).unsqueeze(0).to(device=device)

    B = img_t[:, 0:1, :, :]
    G = img_t[:, 1:2, :, :]
    R = img_t[:, 2:3, :, :]

    gray = 0.114 * B + 0.587 * G + 0.299 * R

    A = estimate_background_light_topk(img_t, gray, top_percent=top_percent)

    denom = torch.maximum(A, 1.0 - A)
    denom = torch.clamp(denom, min=1e-6)

    A_expand = A.view(1, 3, 1, 1)
    denom_view = denom.view(1, 3, 1, 1).to(device=device)

    ratio = (A_expand - img_t) / denom_view

    pad = window_size // 2
    if pad > 0:
        ratio = F.pad(ratio, (pad, pad, pad, pad), mode="replicate")

    local_max = F.max_pool2d(ratio, kernel_size=window_size, stride=1)

    # max over channels
    T_small = torch.max(local_max, dim=1).values
    T_small = torch.clamp(T_small, 0.0, 1.0)

    if downscale is not None and downscale > 1:
        T = F.interpolate(
            T_small.unsqueeze(0),
            size=(H0, W0),
            mode="bilinear",
            align_corners=False
        )
        T = T.squeeze(0).squeeze(0)
    else:
        T = T_small.squeeze(0)

    T_np = T.detach().cpu().numpy().astype(np.float32)
    T_np = np.clip(T_np, 0.0, 1.0)

    return T_np


def generate_rmt_maps(
    input_dir,
    output_dir,
    window_size=15,
    use_cuda=True,
    downscale=None,
    overwrite=True,
    top_percent=0.001,
    smooth_sigma=3.0,
    percentile_norm=False,
    save_npy=False
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    files = [
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    ]
    files = sorted(files)

    print(f"Found {len(files)} images in {input_dir}")

    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    print("Using device:", device)

    for fname in tqdm(files, desc="Generating RMT"):
        in_path = os.path.join(input_dir, fname)

        img_raw = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)
        if img_raw is None:
            print(f"Warning: failed to read {fname}, skip.")
            continue

        if img_raw.ndim == 2:
            img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
        elif img_raw.ndim == 3 and img_raw.shape[2] == 4:
            img_bgr = img_raw[:, :, :3]
        else:
            img_bgr = img_raw[:, :, :3]

        try:
            T_map = calculate_gdcp_transmission_gpu(
                img_bgr=img_bgr,
                window_size=window_size,
                device=device,
                downscale=downscale,
                top_percent=top_percent
            )
        except RuntimeError as e:
            print(f"RuntimeError on {fname}: {e}")
            print("Fallback to CPU.")
            T_map = calculate_gdcp_transmission_gpu(
                img_bgr=img_bgr,
                window_size=window_size,
                device=torch.device("cpu"),
                downscale=None,
                top_percent=top_percent
            )

        # RMT = 1 - T
        RMT_map = 1.0 - T_map
        RMT_map = np.clip(RMT_map, 0.0, 1.0).astype(np.float32)

        if smooth_sigma is not None and smooth_sigma > 0:
            RMT_map = cv2.GaussianBlur(RMT_map, ksize=(0, 0), sigmaX=smooth_sigma)
            RMT_map = np.clip(RMT_map, 0.0, 1.0)

        if percentile_norm:
            RMT_map = robust_percentile_normalize(RMT_map, low=1.0, high=99.0)

        stem = os.path.splitext(fname)[0]

        out_path = os.path.join(output_dir, stem + ".png")

        if (not overwrite) and os.path.exists(out_path):
            continue

        rmt_u8 = (RMT_map * 255.0).round().astype(np.uint8)
        success = cv2.imwrite(out_path, rmt_u8)

        if not success:
            print(f"Warning: failed to save {out_path}")

        if save_npy:
            np.save(os.path.join(output_dir, stem + ".npy"), RMT_map.astype(np.float32))

    print(f"Done. RMT maps saved to: {output_dir}")


def check_rmt_folder(rmt_dir, max_check=10):
    files = [
        f for f in os.listdir(rmt_dir)
        if os.path.splitext(f)[1].lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
    ]
    files = sorted(files)[:max_check]

    print("\n===== Check generated RMT maps =====")
    for fname in files:
        path = os.path.join(rmt_dir, fname)
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if arr is None:
            print(fname, "read failed")
            continue

        if arr.ndim == 3:
            arr = arr[:, :, 0]

        unique_count = len(np.unique(arr))
        print(fname)
        print("  dtype:", arr.dtype)
        print("  min:", arr.min(), "max:", arr.max())
        print("  mean:", float(arr.mean()), "std:", float(arr.std()))
        print("  unique count:", unique_count)
        print("  first unique:", np.unique(arr)[:20])
        print()


if __name__ == "__main__":
    INPUT_DIR = "xxx"
    OUTPUT_DIR = "xxx"
    generate_rmt_maps(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        window_size=15,
        use_cuda=True,
        downscale=None,
        overwrite=True,
        top_percent=0.001,
        smooth_sigma=3.0,
        percentile_norm=False,
        save_npy=False
    )

    check_rmt_folder(OUTPUT_DIR, max_check=10)
   
