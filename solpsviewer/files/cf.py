"""B2 cf files (b2fstate, b2fplasma, b2frates, b2fparam, b2ftrack): a
VERSION record, then blocks of a header ('*cf:', type int, real or char,
count, label) and the data. Either text (formatted) or Fortran sequential
binary with 4-byte record markers. The blocks are indexed when the file
is opened and read when first asked for; a label may occur more than once
(get gives the first, all the list of them)."""

import mmap
import os
import re

import numpy as np

_HEAD = re.compile(rb"^\*cf:\s+(\w+)\s+(\d+)\s+(\S+)[^\n]*\n", re.M)
_NUM = re.compile(rb"[dD]")


class CfError(RuntimeError):
    pass


class CfFile:
    """Blocks of one cf file. get(label) gives a 1D array (int64 or
    float64, Fortran order), a str for char blocks, None when absent."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self._buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) \
                if os.path.getsize(path) else b""
        head = bytes(self._buf[:4])
        self.binary = not (head == b"VERS" or head == b"*cf:")
        self.version = "00.000.000"
        self._blocks = []                 # (label, kind, count, start, end)
        (self._index_binary if self.binary else self._index_text)()
        self._by_label = {}
        for k, b in enumerate(self._blocks):
            self._by_label.setdefault(b[0], []).append(k)
        self._cache = {}

    # ------------------------------------------------------------ index
    def _index_text(self):
        buf = self._buf
        if bytes(buf[:7]) == b"VERSION":
            self.version = bytes(buf[7:17]).decode("ascii", "replace")
        starts, pos = [], 0 if bytes(buf[:4]) == b"*cf:" else -1
        if pos == 0:
            starts.append(0)
        while True:
            pos = buf.find(b"\n*cf:", pos + 1)
            if pos < 0:
                break
            starts.append(pos + 1)
        heads = [_HEAD.match(buf, s) for s in starts]
        heads = [m for m in heads if m is not None]
        for k, m in enumerate(heads):
            end = heads[k + 1].start() if k + 1 < len(heads) else len(buf)
            self._blocks.append((m.group(3).decode(), m.group(1).decode(),
                                 int(m.group(2)), m.end(), end))

    def _index_binary(self):
        buf, n, pos = self._buf, len(self._buf), 0
        first = True
        pending = None
        while pos + 4 <= n:
            size = int(np.frombuffer(buf, "<i4", 1, pos)[0])
            start, end = pos + 4, pos + 4 + size
            if end + 4 > n or size < 0:
                raise CfError("%s: broken record at byte %d" % (self.path,
                                                                pos))
            rec = buf[start:start + min(size, 60)]
            if first and rec[:7] == b"VERSION":
                self.version = bytes(rec[7:17]).decode("ascii", "replace")
            elif pending is None and size == 52 and rec[:4] == b"*cf:":
                kind = bytes(rec[8:16]).decode().strip()
                count = int(np.frombuffer(buf, "<i4", 1, start + 16)[0])
                label = bytes(rec[20:52]).decode().strip()
                pending = (label, kind, count)
            elif pending is not None:
                self._blocks.append(pending + (start, end))
                pending = None
            first = False
            pos = end + 4
        if pending is not None:              # header without data
            self._blocks.append(pending + (n, n))

    # ------------------------------------------------------------ reading
    def __contains__(self, label):
        return label in self._by_label

    def labels(self):
        return [b[0] for b in self._blocks]

    def get(self, label, occurrence=0):
        ks = self._by_label.get(label)
        if not ks or occurrence >= len(ks):
            return None
        k = ks[occurrence]
        if k not in self._cache:
            self._cache[k] = self._read(*self._blocks[k])
        return self._cache[k]

    def all(self, label):
        return [self.get(label, i) for i in
                range(len(self._by_label.get(label, ())))]

    def _read(self, label, kind, count, start, end):
        raw = self._buf[start:end]
        if kind == "char":
            return bytes(raw).decode("ascii", "replace").strip() \
                if self.binary else bytes(raw).decode("ascii",
                                                      "replace").strip()
        if self.binary:
            dt = "<i4" if kind == "int" else "<f8"
            a = np.frombuffer(raw, dt, count)
            return a.astype(np.int64) if kind == "int" else a.copy()
        words = bytes(raw).split()
        if len(words) < count:
            raise CfError("%s: %s has %d of %d values" % (
                self.path, label, len(words), count))
        words = words[:count]
        if kind == "int":
            return np.array(words, dtype=np.int64)
        try:
            return np.array(words, dtype=np.float64)
        except ValueError:                # Fortran D exponents, NaN texts
            return np.array([_real(w) for w in words], dtype=np.float64)

    def scalars(self, label):
        """The values of a block of several scalars ('nCv,nFc,ns') as a
        dict of int or float."""
        a = self.get(label)
        if a is None:
            return None
        return dict(zip(label.split(","), (v.item() for v in a)))

    def close(self):
        if isinstance(self._buf, mmap.mmap):
            self._buf.close()


def _real(word):
    w = _NUM.sub(b"E", word).decode("ascii", "replace")
    try:
        return float(w)
    except ValueError:
        low = w.lower()
        if "nan" in low:
            return float("nan")
        if "inf" in low:
            return float("-inf") if low.startswith("-") else float("inf")
        raise CfError("not a number: %r" % w)
