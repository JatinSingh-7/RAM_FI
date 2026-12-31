"""Local-only, time-based sampling with stream offsets and bounded memory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class Sampling:
    window: float = 4.05
    fps: float = 3.0
    max_seconds: float = 120.0
    max_edge: int = 384
    stride: float | None = None
    audio_track: int = 0
    max_bytes: int = 2_000_000_000

    def __post_init__(self):
        if self.audio_track < 0 or (
            self.stride is not None and not 0.1 <= self.stride <= self.window
        ):
            raise ValueError("Invalid track or stride")
        if not (
            0.5 <= self.window <= 15
            and 0 < self.fps <= 30
            and 0 < self.max_seconds <= 3600
            and 64 <= self.max_edge <= 1024
        ):
            raise ValueError("Invalid sampling limits")
        if (self.max_seconds * self.fps + 1) * self.max_edge**2 * 3 > 600_000_000:
            raise ValueError(
                "Frame budget exceeded. Reduce fps, max_seconds or max_edge"
            )


def timestamp(frame, origin, fallback):
    if frame.pts is None or frame.time_base is None:
        return fallback
    return float(frame.pts * frame.time_base) - origin


def decode(path: Path, cfg: Sampling):
    if not path.is_file():
        raise ValueError("Expected a local media file")
    if not 0 < path.stat().st_size <= cfg.max_bytes:
        raise ValueError("Empty or oversized file")
    rate = 16000
    samples = np.zeros(round(cfg.max_seconds * rate), dtype=np.float32)
    recorded = np.zeros(len(samples), dtype=bool)
    frames, end, sampled_until, truncated = [], 0.0, 0.0, False
    audio_seen = False
    # No remote playlist or network protocols.
    with (
        path.open("rb") as raw,
        av.open(raw, options={"protocol_whitelist": "pipe"}) as inp,
    ):
        video = next(iter(inp.streams.video), None)
        if video and video.codec_context.name not in {
            "png",
            "mjpeg",
            "webp",
            "bmp",
            "tiff",
            "gif",
            "av1",
            "h264",
            "hevc",
            "mpeg4",
            "vp9",
            "vp8",
            "mpeg2video",
            "prores",
            "ffv1",
            "rawvideo",
            "apng",
            "jpeg2000",
        }:
            raise ValueError("Video codec outside supported set")
        tracks = list(inp.streams.audio)
        if cfg.audio_track and cfg.audio_track >= len(tracks):
            raise ValueError("Unknown audio track")
        audio = tracks[cfg.audio_track] if tracks else None
        if audio and not (
            audio.codec_context.name.startswith("pcm_")
            or audio.codec_context.name
            in {
                "aac",
                "mp3",
                "mp3float",
                "flac",
                "opus",
                "vorbis",
                "alac",
                "ac3",
                "eac3",
                "wmav2",
            }
        ):
            raise ValueError("Audio codec outside supported set")
        if video is None and audio is None:
            raise ValueError("No media streams")
        origin = (inp.start_time or 0) / av.time_base
        meta = dict(
            container=inp.format.name,
            video_codec=video.codec_context.name if video else None,
            audio_codec=audio.codec_context.name if audio else None,
            origin=origin,
            duration=inp.duration / av.time_base if inp.duration else None,
            video_streams=len(inp.streams.video),
            audio_streams=len(inp.streams.audio),
        )
        meta.update(
            audio_track=cfg.audio_track if audio else None,
            audio_inventory=[
                dict(
                    index=s.index,
                    channels=s.channels,
                    sample_rate=s.rate,
                    time_base=str(s.time_base),
                    codec=s.codec_context.name,
                    bitrate=s.bit_rate,
                )
                for s in tracks
            ],
            bitrate=inp.bit_rate,
            rotation=0,
            fps=float(video.average_rate) if video and video.average_rate else None,
            pts_fallbacks=0,
            audio_ranges=[],
        )
        if video:
            meta.update(
                video_time_base=str(video.time_base), video_bitrate=video.bit_rate
            )
            meta.update(width=video.width, height=video.height)
            if video.width * video.height > 20_000_000:
                raise ValueError("Video dimensions exceed limit")
        resample = av.AudioResampler(format="fltp", layout="mono", rate=rate)
        next_audio, next_video = 0.0, 0.0
        interval = (
            1 / float(video.average_rate)
            if video and video.average_rate
            else 1 / cfg.fps
        )

        def store(chunk):
            nonlocal next_audio, end, truncated, audio_seen
            start = round(timestamp(chunk, origin, next_audio) * rate)
            x = chunk.to_ndarray().reshape(-1)
            stop = start + len(x)
            next_audio = stop / rate
            if stop > len(samples):
                truncated = True
            lo, hi = max(0, start), min(len(samples), stop)
            if hi > lo:
                samples[lo:hi] = x[lo - start : hi - start]
                recorded[lo:hi] = True
                audio_seen = True
                end = max(end, hi / rate)

        for frame in inp.decode(*[s for s in (video, audio) if s is not None]):
            if isinstance(frame, av.VideoFrame):
                if frame.pts is None:
                    meta["pts_fallbacks"] += 1
                if frame.width * frame.height > 20_000_000:
                    raise ValueError("Changing dimensions exceed limit")
                time = timestamp(frame, origin, next_video)
                next_video = time + interval
                if time >= cfg.max_seconds:
                    truncated = True
                elif time >= -1e-5:
                    end = max(end, min(cfg.max_seconds, next_video))
                    if time + 1e-5 >= sampled_until:
                        scale = min(1.0, cfg.max_edge / max(frame.height, frame.width))
                        small = frame.reformat(
                            width=max(1, round(frame.width * scale)),
                            height=max(1, round(frame.height * scale)),
                            format="rgb24",
                        )
                        rotation = int(getattr(frame, "rotation", 0))
                        meta["rotation"] = rotation
                        pixels = np.rot90(small.to_ndarray(), rotation // 90).copy()
                        frames.append((max(0.0, time), pixels))
                        sampled_until = (int((time + 1e-5) * cfg.fps) + 1) / cfg.fps
            else:
                for chunk in resample.resample(frame):
                    store(chunk)
            if (video is None or next_video >= cfg.max_seconds) and (
                audio is None or next_audio >= cfg.max_seconds
            ):
                truncated |= (
                    meta["duration"] is None
                    or meta["duration"] > cfg.max_seconds + 1e-3
                )
                break
            if max(next_audio, next_video) > cfg.max_seconds + cfg.window:
                truncated = True
                break
        if audio_seen:
            for chunk in resample.resample(None):
                store(chunk)

    if not frames and not recorded.any():
        raise ValueError("No decodable media within sampling range")
    meta.update(
        analyzed_seconds=end,
        truncated=truncated,
        sampled_frames=len(frames),
        decoded_audio_samples=int(recorded.sum()),
    )
    windows = []
    stride = cfg.stride or cfg.window
    for index in range(1 + max(0, int(np.ceil((end - cfg.window) / stride - 1e-7)))):
        start = index * stride
        stop = start + cfg.window
        lo, hi = round(rate * start), round(rate * stop)
        mask = recorded[lo:hi]
        signal = None
        if mask.any():
            positions = np.flatnonzero(mask)
            signal = samples[lo + positions[0] : lo + positions[-1] + 1].copy()
        meta["audio_ranges"].append(
            None
            if signal is None
            else [(lo + int(positions[0])) / rate, (lo + int(positions[-1]) + 1) / rate]
        )
        windows.append(
            (
                start,
                min(end, stop),
                [(t, x) for t, x in frames if start <= t < stop],
                signal,
                float(mask.sum() / max(1, min(hi, round(rate * end)) - lo)),
            )
        )
    return meta, windows
