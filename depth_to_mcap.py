#!/usr/bin/env python3
"""depth_to_mcap.py — Render depth frames as JPEG images and add them as a new
channel in a copy of the source MCAP file.

--npz can be either:
  • a single .npz file   (keys: 'image', 'depth')
  • a directory          all *.npz files inside are read in sorted filename
                         order and their 'depth' arrays are stacked in sequence

colorizes each depth map, saves JPEG files to an output directory, then
writes a new MCAP file that contains all original channels plus a new
'chest/depth' channel using the foxglove.CompressedImage protobuf schema.

Usage:
  python depth_to_mcap.py [options]

Options:
  --npz FILE|DIR      Input .npz file or folder of .npz files
                        (default: depth-anything-3/workspace/gallery/scene/exports/results.npz)
  --mcap_in FILE      Source MCAP      (default: ../Data/gopro1.mcap)
  --mcap_out FILE     Output MCAP      (default: ../Data/gopro1_with_depth.mcap)
  --output_dir DIR    JPEG output dir  (default: depth_frames)
  --topic TOPIC       Depth channel topic name (default: chest/depth)
  --colormap NAME     Matplotlib colormap for depth (default: plasma)

Dependencies:
  pip install mcap mcap-protobuf-support numpy pillow matplotlib
"""

from __future__ import annotations

import argparse
from io import BytesIO
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Depth visualisation
# ---------------------------------------------------------------------------

def depth_to_jpeg(depth: np.ndarray, colormap: str = "plasma") -> bytes:
    """Render a (H, W) float32 depth map as a colorized JPEG (bytes).

    Depth values (in metres) are clipped to the 2nd–98th percentile to reduce
    the influence of near/far outliers, then inverted so that near objects
    appear warm (bright) and distant objects appear cool.
    """
    from matplotlib import colormaps
    from PIL import Image

    p2, p98 = float(np.percentile(depth, 2)), float(np.percentile(depth, 98))
    span = p98 - p2 + 1e-6

    depth_norm = np.clip((depth - p2) / span, 0.0, 1.0)
    depth_norm = 1.0 - depth_norm  # invert: near = hot end of colormap

    cmap = colormaps[colormap]
    rgb = (cmap(depth_norm)[..., :3] * 255).astype(np.uint8)  # drop alpha

    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Protobuf helpers for foxglove.CompressedImage
# ---------------------------------------------------------------------------

def build_compressed_image_schema() -> bytes:
    """Return a serialised FileDescriptorSet that defines foxglove.CompressedImage."""
    from google.protobuf import descriptor_pb2

    fds = descriptor_pb2.FileDescriptorSet()

    # google/protobuf/timestamp.proto (minimal definition)
    ts_file = fds.file.add()
    ts_file.name = "google/protobuf/timestamp.proto"
    ts_file.package = "google.protobuf"
    ts_file.syntax = "proto3"
    ts_msg = ts_file.message_type.add()
    ts_msg.name = "Timestamp"
    f = ts_msg.field.add()
    f.name = "seconds"; f.number = 1; f.type = 3; f.label = 1   # int64
    f = ts_msg.field.add()
    f.name = "nanos";   f.number = 2; f.type = 5; f.label = 1   # int32

    # foxglove/CompressedImage.proto
    ci_file = fds.file.add()
    ci_file.name = "foxglove/CompressedImage.proto"
    ci_file.package = "foxglove"
    ci_file.syntax = "proto3"
    ci_file.dependency.append("google/protobuf/timestamp.proto")
    ci_msg = ci_file.message_type.add()
    ci_msg.name = "CompressedImage"
    f = ci_msg.field.add()
    f.name = "timestamp"; f.number = 1; f.type = 11; f.label = 1
    f.type_name = ".google.protobuf.Timestamp"
    f = ci_msg.field.add()
    f.name = "frame_id"; f.number = 2; f.type = 9;  f.label = 1  # string
    f = ci_msg.field.add()
    f.name = "data";     f.number = 3; f.type = 12; f.label = 1  # bytes
    f = ci_msg.field.add()
    f.name = "format";   f.number = 4; f.type = 9;  f.label = 1  # string

    return fds.SerializeToString()


def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def encode_compressed_image(timestamp_ns: int, jpeg_data: bytes,
                             frame_id: str = "depth", fmt: str = "jpeg") -> bytes:
    """Manually serialise a foxglove.CompressedImage protobuf message."""

    def ld(field_num: int, b: bytes) -> bytes:
        """Length-delimited field (wire type 2)."""
        return _varint((field_num << 3) | 2) + _varint(len(b)) + b

    def vf(field_num: int, v: int) -> bytes:
        """Varint field (wire type 0)."""
        return _varint((field_num << 3) | 0) + _varint(v)

    sec   = timestamp_ns // 1_000_000_000
    nanos = int(timestamp_ns % 1_000_000_000)
    ts = b""
    if sec:   ts += vf(1, sec)
    if nanos: ts += vf(2, nanos)

    msg  = ld(1, ts)                          # field 1: timestamp
    msg += ld(2, frame_id.encode())           # field 2: frame_id
    msg += ld(3, jpeg_data)                   # field 3: data
    msg += ld(4, fmt.encode())                # field 4: format
    return msg


# ---------------------------------------------------------------------------
# NPZ loading (single file or directory)
# ---------------------------------------------------------------------------

def load_depth_maps(npz_path: str) -> np.ndarray:
    """Load and return a stacked (N, H, W) float32 depth array.

    npz_path may be:
      • a single .npz file  — loads its 'depth' key directly
      • a directory         — loads every *.npz file inside in sorted filename
                              order, reads each file's 'depth' key, and
                              concatenates them along axis 0
    """
    if os.path.isfile(npz_path):
        print(f"Loading depth data from file: {npz_path}")
        depth = np.load(npz_path)["depth"]
        print(f"  {len(depth)} frames  shape={depth.shape[1:]}")
        return depth

    if os.path.isdir(npz_path):
        npz_files = sorted(
            f for f in os.listdir(npz_path) if f.lower().endswith(".npz")
        )
        if not npz_files:
            raise FileNotFoundError(f"No .npz files found in directory: {npz_path}")

        print(f"Loading depth data from directory: {npz_path}")
        print(f"  Found {len(npz_files)} .npz files (sorted by name)")

        parts: list[np.ndarray] = []
        for fname in npz_files:
            fpath = os.path.join(npz_path, fname)
            arr = np.load(fpath)["depth"]   # (n, H, W)
            if arr.ndim != 3:
                arr = arr.reshape(1, *arr.shape[-2:])  # try to fix shape if needed
            parts.append(arr)
            print(f"  {fname}: {len(arr)} frames  shape={arr.shape[1:]}")

        depth = np.concatenate(parts, axis=0)
        print(f"  Total: {len(depth)} frames after stacking")
        return depth

    raise FileNotFoundError(f"--npz is neither a file nor a directory: {npz_path}")


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def resolve_timestamp_topic(mcap_in: str, requested: str | None) -> str:
    """Return the topic to read timestamps from.

    If *requested* is given, verify it exists and return it.
    Otherwise, pick the first CompressedVideo topic found in the file,
    falling back to the very first topic if none is video.
    """
    from mcap.reader import make_reader

    with open(mcap_in, "rb") as f:
        summary = make_reader(f).get_summary()

    topics_in_file = [ch.topic for ch in summary.channels.values()]

    if requested:
        if requested not in topics_in_file:
            raise ValueError(
                f"--timestamp_topic {requested!r} not found in MCAP. "
                f"Available topics: {topics_in_file}"
            )
        return requested

    # Auto-detect: prefer CompressedVideo topics (video frames)
    video_topics = [
        ch.topic for ch in summary.channels.values()
        if summary.schemas.get(ch.schema_id) and
           "Video" in (summary.schemas[ch.schema_id].name or "")
    ]
    chosen = video_topics[0] if video_topics else topics_in_file[0]
    print(f"  Auto-detected timestamp topic: {chosen!r}  "
          f"(pass --timestamp_topic to override)")
    return chosen


def run(npz_path: str, mcap_in: str, mcap_out: str, output_dir: str,
        topic: str, colormap: str, timestamp_topic: str | None = None) -> None:
    from mcap.writer import Writer as McapWriter
    from mcap.reader import make_reader

    # 1. Load depth data ---------------------------------------------------
    depth_maps = load_depth_maps(npz_path)
    n_frames   = len(depth_maps)
    print(f"  range=[{depth_maps.min():.3f}, {depth_maps.max():.3f}] m")

    # 2. Collect timestamps from the correct source topic ------------------
    ts_topic = resolve_timestamp_topic(mcap_in, timestamp_topic)
    print(f"\nReading timestamps from topic {ts_topic!r} in: {mcap_in}")
    timestamps: list[int] = []
    with open(mcap_in, "rb") as f:
        rdr = make_reader(f)
        for _, channel, message in rdr.iter_messages(
            topics=[ts_topic], log_time_order=False
        ):
            timestamps.append(message.log_time)
            if len(timestamps) >= n_frames:
                break
    if len(timestamps) < n_frames:
        # Fall back: synthesise remaining timestamps at 30 fps
        base = timestamps[0] if timestamps else 0
        while len(timestamps) < n_frames:
            timestamps.append(base + len(timestamps) * 33_333_333)
        print(f"  Warning: only {len(timestamps)} messages found on {ts_topic!r}; "
              f"remaining timestamps synthesised at 30 fps")
    print(f"  collected {len(timestamps)} timestamps "
          f"({timestamps[0]/1e9:.3f}s – {timestamps[-1]/1e9:.3f}s)")

    # 3. Render depth frames as JPEG and save to disk ----------------------
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nRendering {n_frames} depth frames → {os.path.abspath(output_dir)}")
    jpeg_frames: list[bytes] = []
    for i, depth in enumerate(depth_maps):
        jpeg = depth_to_jpeg(depth, colormap)
        jpeg_frames.append(jpeg)
        out_path = os.path.join(output_dir, f"depth_{i:06d}.jpg")
        with open(out_path, "wb") as fout:
            fout.write(jpeg)
        if (i + 1) % 10 == 0 or i == n_frames - 1:
            print(f"  [{i+1:6d}/{n_frames}] {os.path.basename(out_path)}  "
                  f"({len(jpeg)/1024:.1f} KB)", flush=True)

    # 4. Write new MCAP with original channels + depth channel -------------
    print(f"\nWriting new MCAP: {mcap_out}")
    schema_data = build_compressed_image_schema()

    with open(mcap_in, "rb") as fin, open(mcap_out, "wb") as fout:
        reader  = make_reader(fin)
        summary = reader.get_summary()

        writer = McapWriter(fout)
        writer.start(profile="", library="depth_to_mcap")

        # Re-register all original schemas
        orig_schema_map: dict[int, int] = {}  # old id → new id
        for old_id, schema in summary.schemas.items():
            new_id = writer.register_schema(
                name=schema.name,
                encoding=schema.encoding,
                data=schema.data,
            )
            orig_schema_map[old_id] = new_id

        # Re-register all original channels
        orig_channel_map: dict[int, int] = {}  # old id → new id
        for old_id, channel in summary.channels.items():
            new_schema_id = orig_schema_map.get(channel.schema_id, 0)
            new_id = writer.register_channel(
                topic=channel.topic,
                message_encoding=channel.message_encoding,
                schema_id=new_schema_id,
                metadata=dict(channel.metadata),
            )
            orig_channel_map[old_id] = new_id

        # Register depth schema + channel
        depth_schema_id = writer.register_schema(
            name="foxglove.CompressedImage",
            encoding="protobuf",
            data=schema_data,
        )
        depth_channel_id = writer.register_channel(
            topic=topic,
            message_encoding="protobuf",
            schema_id=depth_schema_id,
        )

        # Copy all original messages
        print("  Copying original messages...", flush=True)
        msg_count = 0
        fin.seek(0)
        reader2 = make_reader(fin)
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
        print(f"  Copied {msg_count} original messages")

        # Write depth messages
        print(f"  Writing {n_frames} depth messages on topic '{topic}'...", flush=True)
        for i, (ts, jpeg) in enumerate(zip(timestamps, jpeg_frames)):
            proto_bytes = encode_compressed_image(ts, jpeg, frame_id="depth")
            writer.add_message(
                channel_id=depth_channel_id,
                log_time=ts,
                data=proto_bytes,
                publish_time=ts,
                sequence=i,
            )

        writer.finish()
        print(f"  Done.")

    print(f"\nOutput MCAP: {os.path.abspath(mcap_out)}")
    print(f"Depth JEPGs: {os.path.abspath(output_dir)}/")


def main():
    p = argparse.ArgumentParser(description="Depth NPZ → JPEG + MCAP channel")
    p.add_argument(
        "--npz",
        default="depth-anything-3/workspace/gallery/scene/exports/results.npz",
        help="Input .npz file, or a directory of .npz files read in sorted order",
    )
    p.add_argument("--mcap_in",  default="../Data/gopro1.mcap",
                   help="Source MCAP file")
    p.add_argument("--mcap_out", default="../Data/gopro1_with_depth.mcap",
                   help="Output MCAP file")
    p.add_argument("--output_dir", default="depth_frames",
                   help="Directory for rendered JPEG depth frames")
    p.add_argument("--topic",
                   help="Topic name for the depth channel in the output MCAP")
    p.add_argument("--colormap", default="plasma",
                   help="Matplotlib colormap for depth rendering (default: plasma)")
    p.add_argument("--timestamp_topic", default=None,
                   help="Topic to read frame timestamps from (default: auto-detect "
                        "first CompressedVideo topic in the MCAP)")
    args = p.parse_args()

    try:
        run(args.npz, args.mcap_in, args.mcap_out,
            args.output_dir, args.topic, args.colormap, args.timestamp_topic)
        sys.exit(0)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
