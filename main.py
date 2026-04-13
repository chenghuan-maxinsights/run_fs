#!/usr/bin/env python3
"""
main.py
────────
Pipeline: .mcap → 抓左右相機幀 + camera-info → undistort/rectify → FastFoundationStereo → 深度寫回 .mcap

用法：
  python main.py --mcap_in /home/max/Desktop/office_data/Office_01.mcap --mcap_out output.mcap --stereo_json /home/max/andrew/new_ego_forkd_3/stereo_calibration.json
  python main.py --mcap_in input.mcap --mcap_out output.mcap \
                 --left_topic /left-camera/image-raw \
                 --right_topic /right-camera/image-raw \
                 --depth_topic /left-camera/depth

目錄結構（跟 main.py 同資料夾）：
  main.py
  extract_images.py
  extract_images_av.py
  depth_to_mcap.py
  undistort_stereo_fisheye_manual.py
  Fast-FoundationStereo/
    weights/23-36-37/model_best_bp2_serialize.pth
    ...
"""

from __future__ import annotations
import argparse
import os
import sys
import json
import tempfile
import logging
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch

# ── 同資料夾 import ──────────────────────────────────────────────────────────
from undistort_stereo_fisheye_manual import stereo_rectify_fisheye
from depth_to_mcap import (
    build_compressed_image_schema,
    encode_compressed_image,
    depth_to_jpeg,
)

# ── Fast-FoundationStereo ────────────────────────────────────────────────────
FFS_DIR = os.path.join(os.path.dirname(__file__), "Fast-FoundationStereo")
if FFS_DIR not in sys.path:
    sys.path.insert(0, FFS_DIR)

from core.utils.utils import InputPadder
from Utils import set_logging_format, set_seed, AMP_DTYPE

# ============================================================
# CONFIG（可由 argparse 覆蓋）
# ============================================================
DEFAULT_LEFT_TOPIC   = "/left-camera/image-raw"
DEFAULT_RIGHT_TOPIC  = "/right-camera/image-raw"
DEFAULT_LEFT_INFO    = "/left-camera/camera-info"
DEFAULT_RIGHT_INFO   = "/right-camera/camera-info"
DEFAULT_DEPTH_TOPIC  = "/left-camera/depth"
DEFAULT_FFS_CKPT     = os.path.join(FFS_DIR, "weights/23-36-37/model_best_bp2_serialize.pth")

SCALE       = 0.6    # FFS 輸入縮放比例
VALID_ITERS = 8
MAX_DISP    = 192

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ============================================================
# 1. 從 camera-info topic 讀取 K, D
# ============================================================
def load_camera_info_from_mcap(mcap_path: str, info_topic: str) -> dict:
    """
    讀取 camera-info topic 第一幀，回傳 dict 含 K(3x3), D(Nx1), width, height
    支援 foxglove.CameraCalibration (protobuf) 格式
    """
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    log.info(f"Reading camera info from topic: {info_topic}")
    with open(mcap_path, "rb") as f:
        rdr = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, _, msg in rdr.iter_decoded_messages(topics=[info_topic]):
            # foxglove.CameraCalibration fields: K, D, width, height
            K = np.array(list(msg.K), dtype=np.float64).reshape(3, 3)
            D = np.array(list(msg.D), dtype=np.float64).reshape(-1, 1)
            w = int(msg.width)
            h = int(msg.height)
            log.info(f"  {info_topic}: {w}x{h}  fx={K[0,0]:.1f}")
            return {"K": K, "D": D, "width": w, "height": h}
    raise RuntimeError(f"No messages found on topic: {info_topic}")


# ============================================================
# 2. 從 mcap 逐幀讀取影像（壓縮影像 or protobuf CompressedImage）
# ============================================================
def _decode_to_queue(mcap_path: str, topic: str, out_q, sentinel=None):
    """
    Worker thread: decode all frames from topic and put (ts, frame) into queue.
    Puts sentinel when done.
    """
    import av
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    from PIL import Image as PILImage
    from extract_images_av import looks_like_image, get_decoder_candidates

    chunks: list = []
    timestamps: list = []
    first_fmt = None

    try:
        with open(mcap_path, "rb") as f:
            rdr = make_reader(f, decoder_factories=[DecoderFactory()])
            for _, ch, msg, decoded in rdr.iter_decoded_messages(topics=[topic]):
                raw = bytes(decoded.data)
                ts  = msg.log_time
                fmt = getattr(decoded, "format", "").lower()
                if first_fmt is None:
                    first_fmt = "image" if looks_like_image(raw) else fmt
                if first_fmt == "image":
                    pil = PILImage.open(BytesIO(raw))
                    pil.load()
                    frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                    out_q.put((ts, frame))
                    continue
                if raw:
                    chunks.append(raw)
                    timestamps.append(ts)

        if first_fmt == "image" or not chunks:
            return

        # AV1 / H264 decode via CodecContext (直接 yield numpy, 不存 PNG)
        decoder_candidates = get_decoder_candidates(first_fmt)
        decoded_frames = []

        for dec_name in decoder_candidates:
            try:
                codec = av.CodecContext.create(dec_name, "r")
                idx = 0
                for chunk in chunks:
                    if not chunk:
                        continue
                    for pkt in codec.parse(chunk):
                        for av_frame in codec.decode(pkt):
                            ts = timestamps[idx] if idx < len(timestamps) else timestamps[-1]
                            img = np.array(av_frame.to_image())
                            frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                            out_q.put((ts, frame))
                            idx += 1
                # flush
                for av_frame in codec.decode(None):
                    ts = timestamps[idx] if idx < len(timestamps) else timestamps[-1]
                    img = np.array(av_frame.to_image())
                    frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    out_q.put((ts, frame))
                    idx += 1
                if idx > 0:
                    log.info(f"  [{topic}] decoded {idx} frames via {dec_name}")
                    return
            except Exception as e:
                log.warning(f"  [{topic}] {dec_name} failed: {e}")
                continue

        # fallback: raw Packet
        for dec_name in decoder_candidates:
            try:
                codec = av.CodecContext.create(dec_name, "r")
                idx = 0
                for chunk in chunks:
                    if not chunk:
                        continue
                    pkt = av.Packet(chunk)
                    for av_frame in codec.decode(pkt):
                        ts = timestamps[idx] if idx < len(timestamps) else timestamps[-1]
                        img = np.array(av_frame.to_image())
                        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        out_q.put((ts, frame))
                        idx += 1
                if idx > 0:
                    log.info(f"  [{topic}] decoded {idx} frames via raw packet {dec_name}")
                    return
            except Exception as e:
                log.warning(f"  [{topic}] raw packet {dec_name} failed: {e}")

        log.error(f"  [{topic}] all decoders failed")

    finally:
        out_q.put(sentinel)


def iter_frames(mcap_path: str, topic: str):
    """
    Generator: yield (log_time_ns, np.ndarray BGR frame)
    直接 decode 到記憶體，不寫 tmp PNG
    """
    import queue
    import threading

    q = queue.Queue(maxsize=32)
    sentinel = object()

    t = threading.Thread(
        target=_decode_to_queue,
        args=(mcap_path, topic, q, sentinel),
        daemon=True,
    )
    t.start()

    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item

    t.join()


# ============================================================
# 3. 建立 rectify maps（呼叫 undistort_stereo_fisheye_manual）
# ============================================================
def build_rectify_maps(left_info: dict, right_info: dict,
                        stereo_json: str | None = None,
                        R_ext: np.ndarray | None = None,
                        T_ext: np.ndarray | None = None):
    """
    建立左右相機的 remap tables。
    stereo_json: 若提供，從 stereo_calibration.json 讀 R, T
    否則用 R_ext, T_ext
    """
    K_left  = left_info["K"]
    D_left  = left_info["D"]
    K_right = right_info["K"]
    D_right = right_info["D"]
    img_size = (left_info["width"], left_info["height"])

    if stereo_json:
        with open(stereo_json) as f:
            ext = json.load(f)
        R = np.array(ext["rotation_matrix"])
        T = np.array(ext["translation_vector"]).flatten()
    elif R_ext is not None and T_ext is not None:
        R = R_ext
        T = T_ext.flatten()
    else:
        raise ValueError("需要提供 stereo_json 或 R_ext/T_ext")

    map1x, map1y, map2x, map2y, newK, _ = stereo_rectify_fisheye(
        K_left, D_left, K_right, D_right, R, T, img_size
    )
    log.info(f"Rectify maps built. newK fx={newK[0,0]:.1f}")
    return map1x, map1y, map2x, map2y, newK, img_size


# ============================================================
# 4. 載入 Fast-FoundationStereo model
# ============================================================
def load_ffs_model(ckpt_path: str, valid_iters: int = VALID_ITERS,
                   max_disp: int = MAX_DISP):
    log.info(f"Loading FastFoundationStereo from: {ckpt_path}")
    model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = valid_iters
    model.args.max_disp    = max_disp
    model.cuda().eval()
    log.info("Model loaded.")
    return model


# ============================================================
# 5. 單幀推理
# ============================================================
def infer_depth(model, img_left: np.ndarray, img_right: np.ndarray,
                scale: float, newK: np.ndarray,
                baseline: float) -> np.ndarray:
    """
    輸入：BGR numpy 影像（rectified）
    輸出：depth map (float32, meters)
    """
    if scale != 1.0:
        img_left  = cv2.resize(img_left,  dsize=None, fx=scale, fy=scale)
        img_right = cv2.resize(img_right, dsize=None, fx=scale, fy=scale)

    h, w = img_left.shape[:2]

    t0 = torch.as_tensor(img_left).cuda().float()[None].permute(0,3,1,2)
    t1 = torch.as_tensor(img_right).cuda().float()[None].permute(0,3,1,2)

    padder = InputPadder(t0.shape, divis_by=32, force_square=False)
    t0, t1 = padder.pad(t0, t1)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
            disp = model.forward(t0, t1, iters=model.args.valid_iters,
                                 test_mode=True, optimize_build_volume="pytorch1")

    disp = padder.unpad(disp.float()).cpu().numpy().reshape(h, w).clip(0, None)

    focal = newK[0, 0] * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(disp > 0, focal * baseline / disp, 0.0).astype(np.float32)

    return depth


# ============================================================
# 6. 主流程
# ============================================================
def run(mcap_in: str, mcap_out: str,
        left_topic: str, right_topic: str,
        left_info_topic: str, right_info_topic: str,
        depth_topic: str,
        stereo_json: str | None,
        ffs_ckpt: str,
        scale: float,
        valid_iters: int,
        max_depth_vis: float = 10.0):

    from mcap.reader import make_reader
    from mcap.writer import Writer as McapWriter

    # ── A. 讀取相機內參 ────────────────────────────────────────
    left_info  = load_camera_info_from_mcap(mcap_in, left_info_topic)
    right_info = load_camera_info_from_mcap(mcap_in, right_info_topic)

    # ── B. 建立 rectify maps ───────────────────────────────────
    map1x, map1y, map2x, map2y, newK, img_size = build_rectify_maps(
        left_info, right_info, stereo_json=stereo_json
    )

    # baseline（從 stereo_json 讀，單位 meter）
    baseline = 0.06  # 預設 6cm，若有 stereo_json 會覆蓋
    if stereo_json:
        with open(stereo_json) as f:
            ext = json.load(f)
        T_vec = np.array(ext["translation_vector"]).flatten()
        baseline = float(np.linalg.norm(T_vec))
    log.info(f"Baseline: {baseline*100:.1f} cm")

    # ── C. 載入 FFS model ──────────────────────────────────────
    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)
    model = load_ffs_model(ffs_ckpt, valid_iters=valid_iters)

    # warmup
    log.info("Warming up model (2 frames)...")
    dummy = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
    for _ in range(2):
        infer_depth(model, dummy, dummy, scale, newK, baseline)
    log.info("Warmup done.")

    # ── D+E. 雙 thread decode + 主線推理 ─────────────────────
    # 左右兩個 topic 同時 decode（各自一個 thread），
    # 主線等兩邊各出一幀就推理，不需要等全部 decode 完
    import queue as _queue
    import threading as _threading

    log.info(f"Parallel decode + inference: {mcap_in}")
    depth_results: list[tuple[int, np.ndarray]] = []

    sentinel = object()
    q_left  = _queue.Queue(maxsize=4)
    q_right = _queue.Queue(maxsize=4)

    t_left  = _threading.Thread(
        target=_decode_to_queue,
        args=(mcap_in, left_topic,  q_left,  sentinel), daemon=True)
    t_right = _threading.Thread(
        target=_decode_to_queue,
        args=(mcap_in, right_topic, q_right, sentinel), daemon=True)

    t_left.start()
    t_right.start()
    log.info("  Decode threads started, waiting for first frames...")

    i = 0
    while True:
        item_l = q_left.get()
        item_r = q_right.get()
        if item_l is sentinel or item_r is sentinel:
            break

        ts_l, frame_l = item_l
        ts_r, frame_r = item_r

        rect_l = cv2.remap(frame_l, map1x, map1y, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r, map2x, map2y, cv2.INTER_LINEAR)
        depth  = infer_depth(model, rect_l, rect_r, scale, newK, baseline)
        depth_results.append((ts_l, depth))
        i += 1
        if i % 10 == 0:
            valid = depth[depth > 0]
            rng = f"[{valid.min():.2f}, {valid.max():.2f}] m" if len(valid) else "no valid"
            log.info(f"  [{i}] {rng}")

    t_left.join()
    t_right.join()
    log.info(f"Processed {i} frame pairs")

    # ── F. 寫回 mcap ───────────────────────────────────────────
    log.info(f"Writing output mcap: {mcap_out}")
    schema_data = build_compressed_image_schema()

    with open(mcap_in, "rb") as fin, open(mcap_out, "wb") as fout:
        reader  = make_reader(fin)
        summary = reader.get_summary()

        writer = McapWriter(fout)
        writer.start(profile="", library="main_pipeline")

        # re-register original schemas
        orig_schema_map: dict[int, int] = {}
        for old_id, schema in summary.schemas.items():
            new_id = writer.register_schema(
                name=schema.name, encoding=schema.encoding, data=schema.data)
            orig_schema_map[old_id] = new_id

        # re-register original channels
        orig_channel_map: dict[int, int] = {}
        for old_id, channel in summary.channels.items():
            new_schema_id = orig_schema_map.get(channel.schema_id, 0)
            new_id = writer.register_channel(
                topic=channel.topic,
                message_encoding=channel.message_encoding,
                schema_id=new_schema_id,
                metadata=dict(channel.metadata),
            )
            orig_channel_map[old_id] = new_id

        # register depth channel
        depth_schema_id = writer.register_schema(
            name="foxglove.CompressedImage",
            encoding="protobuf",
            data=schema_data,
        )
        depth_channel_id = writer.register_channel(
            topic=depth_topic,
            message_encoding="protobuf",
            schema_id=depth_schema_id,
        )

        # copy original messages
        log.info("Copying original messages...")
        fin.seek(0)
        reader2 = make_reader(fin)
        msg_count = 0
        for _, channel, message in reader2.iter_messages(log_time_order=False):
            new_ch_id = orig_channel_map.get(channel.id)
            if new_ch_id is None:
                continue
            writer.add_message(
                channel_id=new_ch_id,
                log_time=message.log_time,
                data=message.data,
                publish_time=message.publish_time,
                sequence=message.sequence,
            )
            msg_count += 1
        log.info(f"  Copied {msg_count} original messages")

        # write depth messages
        log.info(f"Writing {len(depth_results)} depth messages on topic '{depth_topic}'...")
        for seq, (ts, depth) in enumerate(depth_results):
            jpeg = depth_to_jpeg(depth, colormap="plasma")
            proto_bytes = encode_compressed_image(ts, jpeg, frame_id="depth")
            writer.add_message(
                channel_id=depth_channel_id,
                log_time=ts,
                data=proto_bytes,
                publish_time=ts,
                sequence=seq,
            )

        writer.finish()

    log.info(f"Done. Output: {os.path.abspath(mcap_out)}")


# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser(description="mcap → rectify → FastFoundationStereo → depth mcap")
    p.add_argument("--mcap_in",  required=True,  help="Input .mcap file")
    p.add_argument("--mcap_out", required=True,  help="Output .mcap file")
    p.add_argument("--left_topic",       default=DEFAULT_LEFT_TOPIC)
    p.add_argument("--right_topic",      default=DEFAULT_RIGHT_TOPIC)
    p.add_argument("--left_info_topic",  default=DEFAULT_LEFT_INFO)
    p.add_argument("--right_info_topic", default=DEFAULT_RIGHT_INFO)
    p.add_argument("--depth_topic",      default=DEFAULT_DEPTH_TOPIC)
    p.add_argument("--stereo_json",      default=None,
                   help="Path to stereo_calibration.json (R, T). "
                        "If not given, identity rotation is used (test only).")
    p.add_argument("--ffs_ckpt",  default=DEFAULT_FFS_CKPT,
                   help="Path to FFS checkpoint .pth")
    p.add_argument("--scale",       type=float, default=SCALE)
    p.add_argument("--valid_iters", type=int,   default=VALID_ITERS)
    args = p.parse_args()

    run(
        mcap_in          = args.mcap_in,
        mcap_out         = args.mcap_out,
        left_topic       = args.left_topic,
        right_topic      = args.right_topic,
        left_info_topic  = args.left_info_topic,
        right_info_topic = args.right_info_topic,
        depth_topic      = args.depth_topic,
        stereo_json      = args.stereo_json,
        ffs_ckpt         = args.ffs_ckpt,
        scale            = args.scale,
        valid_iters      = args.valid_iters,
    )


if __name__ == "__main__":
    main()