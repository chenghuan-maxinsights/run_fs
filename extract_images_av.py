#!/usr/bin/env python3
from __future__ import annotations
"""Extract frames from an MCAP recording.

Supports foxglove.CompressedVideo (H.264/H.265/AV1) messages encoded as protobuf,
as well as raw JPEG/PNG/WEBP payloads.

Usage:
  python extract_images_av.py [--mcap_file FILE] [--output_dir DIR]
                              [--channel CH [CH ...]] [--max_frames N]

Example:
  python extract_images_av.py \
    --mcap_file /home/max/Desktop/office_data/office_02.mcap \
    --output_dir /home/max/Desktop/office_data/frames \
    --channel /left-camera/image-raw /right-camera/image-raw \
    --max_frames -1

Dependencies:
  pip install mcap mcap-protobuf-support av pillow
"""

import argparse
from io import BytesIO
import os
import sys
import threading


class StreamingBuffer:
    """Thread-safe pipe buffer so PyAV can read a continuous video stream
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
        self._queue.put(None)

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
    if b.startswith(b"\xff\xd8\xff"):  # JPEG
        return True
    if b.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
        return True
    if b.startswith(b"RIFF") and b[8:12] == b"WEBP":  # WEBP
        return True
    return False


def normalize_codec_name(fmt: str | None) -> str | None:
    """Map incoming codec labels to PyAV codec/format names."""
    if not fmt:
        return None

    fmt = fmt.lower().strip()

    mapping = {
        "h264": "h264",
        "avc": "h264",
        "video/h264": "h264",

        "h265": "hevc",
        "hevc": "hevc",
        "video/h265": "hevc",
        "video/hevc": "hevc",

        "av1": "av1",
        "video/av1": "av1",
    }
    return mapping.get(fmt, fmt)


def get_decoder_candidates(fmt: str | None) -> list[str]:
    """Return candidate decoders to try for a given format."""
    codec = normalize_codec_name(fmt)
    if codec == "av1":
        return ["libdav1d", "libaom-av1", "av1"]
    if codec == "hevc":
        return ["hevc"]
    if codec == "h264":
        return ["h264"]
    return [codec] if codec else []


def save_av_frame(frame, output_dir: str, tag: str, saved: list[str], topic_name: str) -> str:
    """Save one decoded AV frame to PNG."""
    out = os.path.join(output_dir, f"frame_{tag}_{len(saved):06d}.png")
    frame.to_image().save(out)
    saved.append(out)
    print(
        f"  [{topic_name}] [{len(saved):4d}] {os.path.basename(out)}  "
        f"{frame.width}x{frame.height}",
        flush=True,
    )
    return out


def decode_chunks_with_codec_context(
    chunks: list[bytes],
    codec_name: str,
    output_dir: str,
    tag: str,
    saved: list[str],
    topic_name: str,
    max_frames: int,
) -> list[str]:
    """Decode chunk list using PyAV CodecContext."""
    import av

    print(
        f"  [{topic_name}] Decoding {len(chunks)} chunks with codec context: {codec_name}",
        flush=True,
    )

    # ---------- Method 1: parse(chunk) -> decode(packet) ----------
    codec = av.CodecContext.create(codec_name, "r")
    try:
        for chunk in chunks:
            if not chunk:
                continue

            packets = codec.parse(chunk)
            for packet in packets:
                frames = codec.decode(packet)
                for frame in frames:
                    save_av_frame(frame, output_dir, tag, saved, topic_name)
                    if max_frames > 0 and len(saved) >= max_frames:
                        return saved

        try:
            frames = codec.decode(None)
            for frame in frames:
                save_av_frame(frame, output_dir, tag, saved, topic_name)
                if max_frames > 0 and len(saved) >= max_frames:
                    return saved
        except Exception:
            pass

        if saved:
            return saved

    except Exception as e:
        print(f"  [{topic_name}] parse() path failed for {codec_name}: {e}", flush=True)

    # ---------- Method 2: raw Packet(chunk) -> decode(packet) ----------
    codec = av.CodecContext.create(codec_name, "r")
    try:
        for chunk in chunks:
            if not chunk:
                continue

            packet = av.Packet(chunk)
            frames = codec.decode(packet)
            for frame in frames:
                save_av_frame(frame, output_dir, tag, saved, topic_name)
                if max_frames > 0 and len(saved) >= max_frames:
                    return saved

        try:
            frames = codec.decode(None)
            for frame in frames:
                save_av_frame(frame, output_dir, tag, saved, topic_name)
                if max_frames > 0 and len(saved) >= max_frames:
                    return saved
        except Exception:
            pass

    except Exception as e:
        print(f"  [{topic_name}] raw Packet path failed for {codec_name}: {e}", flush=True)

    return saved


def decode_chunks_with_streaming_container(
    chunks: list[bytes],
    codec_name: str | None,
    output_dir: str,
    tag: str,
    saved: list[str],
    topic_name: str,
    max_frames: int,
) -> list[str]:
    """Fallback path: stream all chunks through av.open(pipe)."""
    import av

    pretty_codec = codec_name or "auto"
    print(
        f"  [{topic_name}] Fallback: decoding {len(chunks)} chunks as continuous stream ({pretty_codec})...",
        flush=True,
    )

    pipe = StreamingBuffer()

    def feed():
        for chunk in chunks:
            pipe.write(chunk)
        pipe.close()

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()

    try:
        if codec_name is None:
            container = av.open(pipe)
        else:
            container = av.open(pipe, format=codec_name)

        for frame in container.decode(video=0):
            save_av_frame(frame, output_dir, tag, saved, topic_name)
            if max_frames > 0 and len(saved) >= max_frames:
                break
    finally:
        feeder.join(timeout=5)

    return saved


def debug_first_chunks(input_path: str, topic_name: str, n: int = 5) -> None:
    """Print first few payload headers for debugging unsupported streams."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    print(f"\n[DEBUG] Inspecting first {n} messages of topic: {topic_name}")
    with open(input_path, "rb") as f:
        rdr = make_reader(f, decoder_factories=[DecoderFactory()])
        count = 0
        for _, ch, _, proto_msg in rdr.iter_decoded_messages(
            topics=[topic_name], log_time_order=False
        ):
            raw = bytes(proto_msg.data)
            fmt = getattr(proto_msg, "format", "")
            print(f"  msg={count:03d}  topic={ch.topic}")
            print(f"    format = {fmt}")
            print(f"    len    = {len(raw)}")
            print(f"    head32 = {raw[:32].hex()}")
            count += 1
            if count >= n:
                break
    print("[DEBUG] End inspect\n")


def decode_video_chunks(
    chunks: list[bytes],
    first_fmt: str | None,
    output_dir: str,
    tag: str,
    saved: list[str],
    topic_name: str,
    max_frames: int,
) -> list[str]:
    """Decode compressed video chunks with multiple decoder strategies."""
    decoder_candidates = get_decoder_candidates(first_fmt)

    # 1) Try codec-context based decoding
    for decoder_name in decoder_candidates:
        before = len(saved)
        try:
            decode_chunks_with_codec_context(
                chunks=chunks,
                codec_name=decoder_name,
                output_dir=output_dir,
                tag=tag,
                saved=saved,
                topic_name=topic_name,
                max_frames=max_frames,
            )
            if len(saved) > before:
                return saved
        except Exception as e:
            print(
                f"  [{topic_name}] CodecContext decode failed for '{decoder_name}': {e}",
                flush=True,
            )

    # 2) Try streaming container fallback
    for decoder_name in decoder_candidates + [None]:
        before = len(saved)
        try:
            decode_chunks_with_streaming_container(
                chunks=chunks,
                codec_name=decoder_name,
                output_dir=output_dir,
                tag=tag,
                saved=saved,
                topic_name=topic_name,
                max_frames=max_frames,
            )
            if len(saved) > before:
                return saved
        except Exception as e:
            pretty = decoder_name or "auto"
            print(
                f"  [{topic_name}] Streaming decode failed for '{pretty}': {e}",
                flush=True,
            )

    return saved


def decode_channel(input_path: str, channel: str, output_dir: str,
                   max_frames: int) -> list[str]:
    """Decode up to max_frames frames from a single channel and save as PNG."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    topic_name = channel
    tag = sanitize(topic_name)

    output_dir = os.path.join(output_dir, tag)
    os.makedirs(output_dir, exist_ok=True)
    saved: list[str] = []

    chunks: list[bytes] = []
    first_fmt: str | None = None

    with open(input_path, "rb") as f:
        rdr = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, _, proto_msg in rdr.iter_decoded_messages(
            topics=[topic_name], log_time_order=False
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
                print(f"  [{topic_name}] [{len(saved):4d}] {os.path.basename(out)}")
                if max_frames > 0 and len(saved) >= max_frames:
                    break
                continue

            if raw:
                chunks.append(raw)

    if first_fmt == "image":
        return saved

    if not chunks:
        print(f"  [{topic_name}] No messages found.")
        return saved

    saved = decode_video_chunks(
        chunks=chunks,
        first_fmt=first_fmt,
        output_dir=output_dir,
        tag=tag,
        saved=saved,
        topic_name=topic_name,
        max_frames=max_frames,
    )

    if not saved:
        print(
            f"  [{topic_name}] WARNING: 0 frames decoded. "
            f"Stream may use unsupported packetization/encapsulation for format '{first_fmt}'.",
            flush=True,
        )

    return saved


def save_frames(input_path: str, output_dir: str, channels: list[str] | None,
                max_frames: int) -> dict[str, list[str]]:
    """Decode frames for each requested channel."""
    from mcap.reader import make_reader

    os.makedirs(output_dir, exist_ok=True)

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
    p.add_argument("--debug_first", type=int, default=0,
                   help="Print the first N payload headers per requested topic for debugging")
    args = p.parse_args()

    print(f"Reading:    {args.mcap_file}")
    print(f"Output dir: {os.path.abspath(args.output_dir)}")
    print(f"Channels:   {args.channel or '(all)'}")
    print(f"Max frames: {args.max_frames}")

    try:
        if args.debug_first > 0 and args.channel:
            for topic_name in args.channel:
                debug_first_chunks(args.mcap_file, topic_name, n=args.debug_first)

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