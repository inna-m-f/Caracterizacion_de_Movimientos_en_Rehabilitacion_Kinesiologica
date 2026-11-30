"""Utilidades de codificación de video compatible con navegadores web (H.264 / yuv420p)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def transcodificar_h264(mp4_path: str | Path) -> bool:
    """Convierte un MP4 (p. ej. mp4v de OpenCV) a H.264 + yuv420p para reproducción nativa en navegador/Drive.

    Intenta primero `ffmpeg` si está en PATH y usa `PyAV` (libx264) como respaldo automático.
    Devuelve True si la transcodificación se completó correctamente.
    """
    src = Path(mp4_path)
    if not src.exists():
        return False
    tmp = src.with_suffix(".h264.mp4")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and tmp.exists():
            tmp.replace(src)
            return True
        tmp.unlink(missing_ok=True)

    try:
        import av  # type: ignore[import-untyped]

        if "libx264" not in av.codecs_available:
            return False
        with av.open(str(src)) as inp:
            in_stream = inp.streams.video[0]
            fps = in_stream.average_rate or 30
            out_w = in_stream.width - (in_stream.width % 2)
            out_h = in_stream.height - (in_stream.height % 2)
            with av.open(str(tmp), mode="w") as out:
                out_stream = out.add_stream("libx264", rate=fps)
                out_stream.width = out_w
                out_stream.height = out_h
                out_stream.pix_fmt = "yuv420p"
                out_stream.options = {"preset": "fast", "crf": "23", "movflags": "+faststart"}
                for frame in inp.decode(video=0):
                    if frame.width != out_w or frame.height != out_h:
                        frame = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                    for pkt in out_stream.encode(frame):
                        out.mux(pkt)
                for pkt in out_stream.encode():
                    out.mux(pkt)
        if tmp.exists():
            tmp.replace(src)
            return True
    except Exception:
        tmp.unlink(missing_ok=True)
    return False
