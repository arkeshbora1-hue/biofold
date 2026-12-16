"""Streaming downloader with size gate, caching, and no silent fallbacks."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests

from ..paths import RAW

UA = "biofold/0.1 (research; contact via repository)"
SIZE_GATE_BYTES = 500 * 1024 * 1024  # spec: ask before anything larger


class DownloadRefused(RuntimeError):
    pass


def fetch(
    url: str,
    dest: Path | None = None,
    *,
    subdir: str = "",
    filename: str | None = None,
    allow_large: bool = False,
    timeout: int = 120,
) -> Path:
    """Download `url` to data/raw/<subdir>/<filename>, caching on disk.

    Raises DownloadRefused if the server advertises more than SIZE_GATE_BYTES and
    allow_large is False. Raises requests.HTTPError on a non-2xx response. Never
    returns a path to fabricated or partial content: the write is atomic via a
    .part file that is only renamed once the stream completes.
    """
    if dest is None:
        name = filename or url.rstrip("/").split("/")[-1].split("?")[0] or "download.bin"
        dest = RAW / subdir / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": UA}) as r:
        r.raise_for_status()
        advertised = int(r.headers.get("Content-Length") or 0)
        if advertised > SIZE_GATE_BYTES and not allow_large:
            raise DownloadRefused(
                f"{url} advertises {advertised / 1e6:.0f} MB, over the "
                f"{SIZE_GATE_BYTES / 1e6:.0f} MB gate. Pass allow_large=True to override."
            )
        part = dest.with_suffix(dest.suffix + ".part")
        written = 0
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                fh.write(chunk)
                written += len(chunk)
                if written > SIZE_GATE_BYTES and not allow_large:
                    fh.close()
                    part.unlink(missing_ok=True)
                    raise DownloadRefused(
                        f"{url} exceeded the {SIZE_GATE_BYTES / 1e6:.0f} MB gate mid-stream."
                    )
                if advertised:
                    pct = 100 * written / advertised
                    print(f"\r  {dest.name}: {written / 1e6:6.1f} MB ({pct:5.1f}%)",
                          end="", file=sys.stderr)
        print(file=sys.stderr)
        part.replace(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
