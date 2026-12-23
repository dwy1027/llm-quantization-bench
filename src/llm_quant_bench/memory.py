"""Process memory tracking."""

from __future__ import annotations

import os
import threading
import time
from typing import Iterable

import psutil


def _rss_bytes(proc: psutil.Process) -> int:
    total = 0
    try:
        total += proc.memory_info().rss
    except (psutil.Error, OSError):
        return 0
    try:
        children = proc.children(recursive=True)
    except (psutil.Error, OSError):
        children = []
    for child in children:
        try:
            total += child.memory_info().rss
        except (psutil.Error, OSError):
            continue
    return total


class PeakMemoryMonitor:
    """Sample RSS of this process (and children) on a background thread."""

    def __init__(
        self,
        interval_s: float = 0.05,
        include_children: bool = True,
        pid: int | None = None,
    ) -> None:
        self.interval_s = interval_s
        self.include_children = include_children
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pid = pid or os.getpid()
        self._proc = psutil.Process(self._pid)

    def _sample_once(self) -> None:
        if self.include_children:
            rss = _rss_bytes(self._proc)
        else:
            try:
                rss = self._proc.memory_info().rss
            except (psutil.Error, OSError):
                rss = 0
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            time.sleep(self.interval_s)

    def start(self) -> "PeakMemoryMonitor":
        self.peak_rss_bytes = 0
        self._sample_once()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        return self.peak_rss_bytes

    def __enter__(self) -> "PeakMemoryMonitor":
        return self.start()

    def __exit__(self, *exc: Iterable[object]) -> None:
        self.stop()


def bytes_to_mib(n: int | float) -> float:
    return float(n) / (1024.0 * 1024.0)


def path_size_bytes(path: str | os.PathLike[str]) -> int:
    p = os.fspath(path)
    if os.path.isfile(p):
        return os.path.getsize(p)
    total = 0
    for root, _dirs, files in os.walk(p):
        for name in files:
            fp = os.path.join(root, name)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total
