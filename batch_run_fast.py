"""
run_fast_foundation_stereo.py
──────────────────────────────
Fast-FoundationStereo batch inference
對應原本 FoundationStereo 的 pipeline

輸入：
  frames_left/  frames_right/  (rectified PNG)
輸出：
  npy_fastFS/   *.npy  (depth in meters)
  vis_fastFS/   *.png  (disparity visualization)

用法：
  cd /path/to/Fast-FoundationStereo
  python run_fast_foundation_stereo.py
"""
import os
import sys
import glob
import logging
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
from tqdm import tqdm

# ===== Fast-FoundationStereo repo 路徑 =====
FFS_DIR = "/home/max/FoundationStereo/Fast-FoundationStereo"   # ← 改成你的路徑
if FFS_DIR not in sys.path:
    sys.path.insert(0, FFS_DIR)

from core.utils.utils import InputPadder
from Utils import set_logging_format, set_seed, vis_disparity

# ===== CONFIG =====
MAIN_PATH  = "/home/max/andrew/recording_chao"
LEFT_DIR   = Path(f"{MAIN_PATH}/frames_left")
RIGHT_DIR  = Path(f"{MAIN_PATH}/frames_right")
OUT_ROOT   = Path(MAIN_PATH)

CKPT_PATH  = f"{FFS_DIR}/weights/23-36-37/model_best_bp2_serialize.pth"

SCALE       = 0.5    # 縮放比例（建議 0.5~1.0）
VALID_ITERS = 8      # refinement 次數（4=快, 8=準）
MAX_DISP    = 192    # 最大視差（近物 <0.1m 需要加大）
SKIP_FRAMES = 0      # 跳過前 N 幀（0=不跳）

# 相機內參（depth = focal * baseline / disp）
FOCAL_PX  = 868   # ← 填你的焦距（pixel）
BASELINE  = 0.055   # ← 填你的 baseline（meter）
# ==================


def load_model(ckpt_path: str, valid_iters: int = 8, max_disp: int = 192):
    """載入 Fast-FoundationStereo model（serialize checkpoint）"""
    # FFS 用 torch.load 直接載入整個 model 物件，不是 state_dict
    model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = valid_iters
    model.args.max_disp    = max_disp
    model.cuda().eval()
    logging.info(f"Model loaded from {ckpt_path}")
    return model


def run_one_pair(model, left_file: str, right_file: str,
                 scale: float, valid_iters: int):
    img0 = imageio.imread(left_file)
    img1 = imageio.imread(right_file)

    # resize
    if scale != 1.0:
        img0 = cv2.resize(img0, dsize=None, fx=scale, fy=scale)
        img1 = cv2.resize(img1, dsize=None, fx=scale, fy=scale)

    h, w = img0.shape[:2]
    img0_ori = img0.copy()

    img0_t = torch.as_tensor(img0).cuda().float()[None].permute(0,3,1,2)
    img1_t = torch.as_tensor(img1).cuda().float()[None].permute(0,3,1,2)

    padder = InputPadder(img0_t.shape, divis_by=32, force_square=False)
    img0_t, img1_t = padder.pad(img0_t, img1_t)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=True):
            disp = model.forward(img0_t, img1_t, iters=valid_iters, test_mode=True, optimize_build_volume="pytorch1")

    disp = padder.unpad(disp.float())
    disp = disp.data.cpu().numpy().reshape(h, w)

    # depth (meters)
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(disp > 0,
                         FOCAL_PX * scale * BASELINE / disp,
                         0.0).astype(np.float32)

    # visualization
    vis = vis_disparity(disp)
    vis = np.concatenate([img0_ori, vis], axis=1)

    return depth, vis


def main():
    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    vis_dir = OUT_ROOT / "vis_fastFS"
    npy_dir = OUT_ROOT / "npy_fastFS"
    vis_dir.mkdir(parents=True, exist_ok=True)
    npy_dir.mkdir(parents=True, exist_ok=True)

    left_frames  = sorted(glob.glob(str(LEFT_DIR  / "*.png")))
    right_frames = sorted(glob.glob(str(RIGHT_DIR / "*.png")))

    assert len(left_frames)  > 0, f"No png in {LEFT_DIR}"
    assert len(right_frames) > 0, f"No png in {RIGHT_DIR}"
    assert len(left_frames) == len(right_frames), \
        f"Frame count mismatch: L={len(left_frames)} R={len(right_frames)}"

    print(f"Found {len(left_frames)} frame pairs")
    print(f"SCALE={SCALE}  VALID_ITERS={VALID_ITERS}  SKIP={SKIP_FRAMES}")

    # warmup (1st run is slow due to compilation)
    model = load_model(CKPT_PATH, valid_iters=VALID_ITERS, max_disp=MAX_DISP)
    print("Warming up...")
    for i in range(min(2, len(left_frames))):
        run_one_pair(model, left_frames[i], right_frames[i], SCALE, VALID_ITERS)
    print("Warmup done.")

    for idx, (lf, rf) in enumerate(tqdm(zip(left_frames, right_frames),
                                         total=len(left_frames))):
        # skip
        if idx < SKIP_FRAMES:
            continue

        frame_id = Path(lf).stem   # e.g. "0001"

        depth, vis = run_one_pair(model, lf, rf, SCALE, VALID_ITERS)

        np.save(str(npy_dir / f"{frame_id}.npy"), depth)
        imageio.imwrite(str(vis_dir / f"{frame_id}.png"), vis)

    logging.info(f"Done.  npy → {npy_dir}")
    logging.info(f"Done.  vis → {vis_dir}")


if __name__ == "__main__":
    main()