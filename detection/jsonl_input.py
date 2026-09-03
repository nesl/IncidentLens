"""Durable, optionally-following JSONL input for the IncidentLens pipeline."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import time


class DurableJSONLReader:
    """Yield complete records and advance state only when their ACK is written."""

    def __init__(self, path: Path, state_path: Path, *, follow: bool, poll_seconds: float):
        self.path = Path(path)
        self.state_path = Path(state_path)
        self.follow = follow
        self.poll_seconds = poll_seconds
        self._stream = None
        self.pending_offset = None
        self._saved_state = self._load_state()
        self.committed_offset = max(0, int(self._saved_state.get("offset", 0)))

    def _load_state(self) -> dict:
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (FileNotFoundError, TypeError, ValueError, json.JSONDecodeError):
            return {}

    def _identity(self) -> dict:
        stat = self.path.stat()
        with self.path.open("rb") as stream:
            # The first complete record is stable while an append-only stream
            # grows, unlike an arbitrary prefix shorter than its limit.
            prefix = stream.readline(25_000_001)
        return {"stream": str(self.path.resolve()), "device": stat.st_dev,
                "inode": stat.st_ino, "prefix_sha256": hashlib.sha256(prefix).hexdigest()}

    def _open(self):
        while not self.path.exists():
            if not self.follow:
                return False
            time.sleep(self.poll_seconds)
        stat = self.path.stat()
        identity = self._identity()
        saved_identity = {key: self._saved_state.get(key) for key in identity}
        if ((any(value is not None for value in saved_identity.values()) and saved_identity != identity)
                or self.committed_offset > stat.st_size):
            self.committed_offset = 0
        self._stream = self.path.open("rb")
        self._current_identity = identity
        self._stream.seek(self.committed_offset)
        return True

    def acknowledge(self, accepted: bool) -> None:
        if not accepted or self.pending_offset is None:
            return
        self.committed_offset = self.pending_offset
        self.pending_offset = None
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        state = {**self._current_identity, "offset": self.committed_offset}
        temporary.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
        temporary.replace(self.state_path)
        self._saved_state = state

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if self.pending_offset is not None:
            raise RuntimeError("previous JSONL observation was not successfully processed")
        if self._stream is None and not self._open():
            raise StopIteration
        while True:
            start = self._stream.tell()
            line = self._stream.readline()
            if line.endswith(b"\n"):
                if not line.strip():
                    self.committed_offset = self._stream.tell()
                    continue
                self.pending_offset = self._stream.tell()
                return line.decode("utf-8")
            self._stream.seek(start)
            if not self.follow:
                raise StopIteration
            time.sleep(self.poll_seconds)

    def close(self):
        if self._stream is not None:
            self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class AckWriter:
    def __init__(self, reader: DurableJSONLReader):
        self.reader = reader
        self._buffer = ""

    def write(self, value: str):
        self._buffer += value
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                response = json.loads(line)
                self.reader.acknowledge(bool(response.get("ok")))
        return len(value)

    def flush(self):
        return None

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class JSONLConnection:
    def __init__(self, reader: DurableJSONLReader):
        self.reader = reader
        self.writer = AckWriter(reader)

    def makefile(self, mode: str, **_):
        return self.reader if "r" in mode else self.writer

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.reader.close()


class JSONLServer:
    """Small source adapter matching the subset of the socket server API used here."""

    def __init__(self, path: Path, state_path: Path, *, follow: bool, poll_seconds: float):
        self.connection = JSONLConnection(
            DurableJSONLReader(path, state_path, follow=follow, poll_seconds=poll_seconds)
        )
        self.accepted = False

    def setsockopt(self, *_): pass
    def bind(self, *_): pass
    def listen(self, *_): pass

    def accept(self):
        if self.accepted:
            raise RuntimeError("JSONL input supports one pipeline connection")
        self.accepted = True
        return self.connection, ("jsonl", 0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.reader.close()
