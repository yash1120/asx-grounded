"""Atomic file replacement, so an interrupted run never leaves a half-written file."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


@contextmanager
def atomic_write(dest: Path) -> Iterator[IO[bytes]]:
    """Yield a temp file beside ``dest``; rename it over ``dest`` only if the block succeeds."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            yield fh
        tmp.chmod(0o644)  # mkstemp creates 0600, which would hide the file from other users
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
