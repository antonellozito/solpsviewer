"""The reader process (reader.py) seen from the GUI: requests sent as JSON
lines, answers delivered to callbacks in the event loop; when the process
ends (a crash of the access layer), the requests waiting get the error and
the next request starts it again."""

import base64
import io
import json
import os

import numpy as np

from solpspy.qt import QtCore

READER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "reader.py")


def _decode(obj):
    if isinstance(obj, dict):
        if set(obj) == {"__array__"}:
            return np.load(io.BytesIO(base64.b64decode(obj["__array__"])),
                           allow_pickle=False)
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


class ReaderClient(QtCore.QObject):
    def __init__(self, cmd, env, parent=None):
        super().__init__(parent)
        self.cmd, self.env = list(cmd), dict(env)
        self.proc = None
        self.pending = {}           # id -> callback(result, error)
        self.next_id = 1
        self.buffer = b""
        self.last_error = ""

    def _start(self):
        proc = QtCore.QProcess(self)
        penv = QtCore.QProcessEnvironment()
        for k, v in self.env.items():
            penv.insert(k, v)
        proc.setProcessEnvironment(penv)
        proc.readyReadStandardOutput.connect(self._read)
        proc.readyReadStandardError.connect(self._stderr)
        proc.finished.connect(self._finished)
        proc.start(self.cmd[0], self.cmd[1:] + [READER])
        self.proc, self.buffer = proc, b""

    def request(self, cmd, args, callback):
        """Send cmd with args; callback(result, None) or (None, error)."""
        if self.proc is None or self.proc.state() == \
                QtCore.QProcess.NotRunning:
            self._start()
        ident = self.next_id
        self.next_id += 1
        self.pending[ident] = callback
        line = json.dumps({"id": ident, "cmd": cmd, "args": args}) + "\n"
        self.proc.write(line.encode())
        return ident

    def busy(self):
        return bool(self.pending)

    def _stderr(self):
        text = bytes(self.proc.readAllStandardError()).decode(
            errors="replace").strip()
        if text:
            self.last_error = text.splitlines()[-1][:300]

    def _read(self):
        self.buffer += bytes(self.proc.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            callback = self.pending.pop(msg.get("id"), None)
            if callback is None:
                continue
            if msg.get("ok"):
                callback(_decode(msg.get("result")), None)
            else:
                callback(None, msg.get("error", "error"))

    def _finished(self, code, status):
        why = "the IMAS reader stopped (%s)" % (
            "crashed" if status == QtCore.QProcess.CrashExit else
            "exit code %d" % code)
        if self.last_error:
            why += ": " + self.last_error
        pending, self.pending = self.pending, {}
        for callback in pending.values():
            callback(None, why)
        self.proc = None

    def stop(self):
        if self.proc is not None:
            self.proc.finished.disconnect(self._finished)
            self.proc.closeWriteChannel()
            if not self.proc.waitForFinished(2000):
                self.proc.kill()
                self.proc.waitForFinished(1000)
            self.proc = None
        self.pending = {}
