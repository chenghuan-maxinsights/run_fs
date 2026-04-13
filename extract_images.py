#!/usr/bin/env python3
from __future__ import annotations
"""Extract frames from an MCAP recording.

Supports foxglove.CompressedVideo (H.264/H.265) messages encoded as protobuf,
as well as raw JPEG/PNG payloads.

Usage:
  python extract_images.py [--mcap_file FILE] [--output_dir DIR]
                           [--channel CH [CH ...]] [--max_frames N]

Examples:
  # single channel
  python extract_images.py --channel chest

  # multiple channels
  python extract_images.py --channel videoFL videoFR

  # all channels
  python extract_images.py

Dependencies:
  pip install mcap mcap-protobuf-support av pillow
"""


'''
python extract_images.py \
  --mcap_file /home/max/Desktop/office_data/office_02.mcap \
  --output_dir /home/max/Desktop/office_data/frames \
  --channel /left-camera/image-raw /right-camera/image-raw \
  --max_frames -1
'''

import argparse
from io import BytesIO
import os
import sys
import threading


class StreamingBuffer:
    """Thread-safe pipe buffer so PyAV can read a continuous H.264 stream
    while a feeder thread writes MCAP message payloads into it.
    """

    def __init__(self):
        import queue
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
        self._buf = b""
        self._done = False

    def write(self, data: bytes):
        self._queue.put(data)

    def close(self):
        self._queue.put(None)  # sentinel

    def read(self, n: int) -> bytes:
        while len(self._buf) < n and not self._done:
            chunk = self._queue.get()
            if chunk is None:
                self._done = True
                break
            self._buf += chunk
        result, self._buf = self._buf[:n], self._buf[n:]
        return result

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 1 and offset == 0:
            return 0
        raise OSError("StreamingBuffer does not support seeking")

    def seekable(self) -> bool:
        return False


def sanitize(name: str) -> str:
    """Make a topic/channel name safe for use in a filename."""
    return name.replace("/", "_").replace(" ", "_")


def looks_like_image(b: bytes) -> bool:
    if not b:
        return False
    if b.startswith(b"\xff\xd8\xff"):
        return True
    if b.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if b.startswith(b"RIFF") and b[8:12] == b"WEBP":
        return True
    return False


def decode_channel(input_path: str, channel: str, output_dir: str,
                   max_frames: int) -> list[str]:
    """Decode up to max_frames frames from a single channel and save as PNG.

    Files are named: frame_{channel}_{n:06d}.png
    Returns the list of saved file paths.
    """
    import av
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    tag = sanitize(channel)
    saved: list[str] = []

    # Collect message payloads for this channel
    chunks: list[bytes] = []
    first_fmt: str | None = None

    with open(input_path, "rb") as f:
        rdr = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, _, proto_msg in rdr.iter_decoded_messages(
            topics=[channel], log_time_order=False
        ):
            raw = bytes(proto_msg.data)
            fmt = getattr(proto_msg, "format", "").lower()

            if first_fmt is None:
                first_fmt = "image" if looks_like_image(raw) else fmt

            if first_fmt == "image":
                from PIL import Image
                img = Image.open(BytesIO(raw))
                img.load()
                out = os.path.join(output_dir, f"frame_{tag}_{len(saved):06d}.png")
                img.save(out)
                saved.append(out)
                print(f"  [{channel}] [{len(saved):4d}] {os.path.basename(out)}")
                if max_frames > 0 and len(saved) >= max_frames:
                    break
                continue

            if raw:   # skip empty payloads (trailing sentinel messages)
                chunks.append(raw)

    if first_fmt == "image":
        return saved

    if not chunks:
        print(f"  [{channel}] No messages found.")
        return saved

    # Stream-decode H.264/H.265 through a single persistent decoder
    print(f"  [{channel}] Decoding {len(chunks)} chunks as continuous {first_fmt} stream...",
          flush=True)

    pipe = StreamingBuffer()

    def feed():
        for chunk in chunks:
            pipe.write(chunk)
        pipe.close()

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()

    try:
        # container = av.open(pipe, format="h264")
        container = av.open(pipe)
        for frame in container.decode(video=0):
            out = os.path.join(output_dir, f"frame_{tag}_{len(saved):06d}.png")
            frame.to_image().save(out)
            saved.append(out)
            print(f"  [{channel}] [{len(saved):4d}] {os.path.basename(out)}  "
                  f"{frame.width}x{frame.height}", flush=True)
            if max_frames > 0 and len(saved) >= max_frames:
                break
    finally:
        feeder.join(timeout=5)

    return saved


def save_frames(input_path: str, output_dir: str, channels: list[str] | None,
                max_frames: int) -> dict[str, list[str]]:
    """Decode frames for each requested channel.

    If channels is None or empty, all topics in the file are used.
    Returns a dict mapping topic → list of saved paths.
    """
    from mcap.reader import make_reader

    os.makedirs(output_dir, exist_ok=True)

    # Resolve channels: if not specified, use all topics in the file
    if not channels:
        with open(input_path, "rb") as f:
            summary = make_reader(f).get_summary()
        channels = [ch.topic for ch in summary.channels.values()]
        print(f"  No channels specified — using all: {channels}")

    results: dict[str, list[str]] = {}
    for channel in channels:
        print(f"\n--- Channel: {channel} ---")
        results[channel] = decode_channel(input_path, channel, output_dir, max_frames)
        print(f"  Saved {len(results[channel])} frames for '{channel}'")

    return results


def main():
    p = argparse.ArgumentParser(description="Extract frames from MCAP")
    p.add_argument("--mcap_file", default="../Data/gopro1.mcap",
                   help="Input .mcap file path")
    p.add_argument("--output_dir", default="frames",
                   help="Output directory for extracted frames (default: frames/)")
    p.add_argument("--channel", nargs="+", metavar="CHANNEL",
                   help="One or more channel/topic names, e.g. --channel videoFL videoFR")
    p.add_argument("--max_frames", type=int, default=100,
                   help="Max frames to extract per channel (default: 100, -1 for all)")
    args = p.parse_args()

    print(f"Reading:    {args.mcap_file}")
    print(f"Output dir: {os.path.abspath(args.output_dir)}")
    print(f"Channels:   {args.channel or '(all)'}")
    print(f"Max frames: {args.max_frames}")

    try:
        results = save_frames(args.mcap_file, args.output_dir,
                              args.channel, args.max_frames)
        total = sum(len(v) for v in results.values())
        print(f"\nDone. {total} frames total saved to: {os.path.abspath(args.output_dir)}")
        for channel, paths in results.items():
            print(f"  {channel}: {len(paths)} frames")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

# %%
