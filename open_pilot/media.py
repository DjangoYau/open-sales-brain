"""Standard-container media readers for Open Sales Brain (JPEG/PNG/WebP, 16kHz WAV, MP4 keyframes)."""
from __future__ import annotations

import base64
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List


class MediaReadError(RuntimeError):
    """Raised when standard media bytes are malformed or unreadable."""


def sniff_image_mime(data: bytes, fallback: str = "image/jpeg") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return fallback


def is_standard_wav(data: bytes) -> bool:
    return len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def prepare_image_bytes(data: bytes, content_type: str = "") -> Dict[str, Any]:
    if not data:
        raise MediaReadError("empty_image_bytes")
    mime = sniff_image_mime(data, fallback=content_type or "image/jpeg")
    return {
        "kind": "image",
        "mime_type": mime,
        "data_b64": base64.b64encode(data).decode("ascii"),
        "size_bytes": len(data),
    }


def extract_video_keyframes(data: bytes, *, max_frames: int = 3, timeout: int = 15) -> List[str]:
    """Extract JPEG keyframes from standard MP4 video bytes via ffmpeg when available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not data:
        return []
    frames: List[str] = []
    with tempfile.TemporaryDirectory(prefix="pilot_vid_") as tmp:
        in_path = Path(tmp) / "input.mp4"
        in_path.write_bytes(data)
        out_pat = str(Path(tmp) / "frame_%02d.jpg")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(in_path),
            "-vf", "fps=1/2,scale='min(720,iw)':-2",
            "-frames:v", str(max(1, int(max_frames))),
            out_pat,
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError):
            return []
        for frame_file in sorted(Path(tmp).glob("frame_*.jpg"))[:max_frames]:
            raw = frame_file.read_bytes()
            if raw:
                frames.append(base64.b64encode(raw).decode("ascii"))
    return frames
