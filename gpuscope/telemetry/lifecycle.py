"""Liveness signals for diagnosing crashes and hangs.

``Heartbeat`` records where the loop is once per interval, so a rank stuck
inside a step still leaves a trail.

``ExitRecorder`` leaves a final record when the process dies in a way Python
can observe:

  - an uncaught exception, via ``sys.excepthook``
  - SIGTERM, which is how torchrun stops the surviving ranks after one fails.
    Recorded from a watcher thread woken by ``signal.set_wakeup_fd``, so it
    works even while the main thread is blocked inside a collective.

SIGKILL (including the kernel OOM killer) and segfaults leave nothing. That
silence is itself the signal diagnosis uses to tell the rank that died from
the ranks that were stopped because of it.
"""

from __future__ import annotations

import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable

Sink = Callable[[dict[str, Any]], None]
Position = Callable[[], dict[str, Any]]


class Heartbeat:
    def __init__(self, position: Position, sink: Sink, base: dict[str, Any], interval: float):
        self._position = position
        self._sink = sink
        self._base = base
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpuscope-heartbeat", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sink({"type": "hb", **self._base, "ts": round(time.time(), 6), **self._position()})


class ExitRecorder:
    def __init__(self, position: Position, sink: Sink, base: dict[str, Any]):
        self._position = position
        self._sink = sink
        self._base = base
        self._lock = threading.Lock()
        self._done = False
        self._prev_excepthook = None
        self._sockets: tuple[socket.socket, socket.socket] | None = None
        self._owner_pid = os.getpid()

    def install(self) -> None:
        self._prev_excepthook = sys.excepthook
        sys.excepthook = self._excepthook
        self._install_sigterm()

    def uninstall(self) -> None:
        if self._prev_excepthook is not None and sys.excepthook == self._excepthook:
            sys.excepthook = self._prev_excepthook
        if self._sockets is not None and threading.current_thread() is threading.main_thread():
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            for s in self._sockets:
                s.close()
            self._sockets = None

    def _install_sigterm(self) -> None:
        # Only take SIGTERM over when nobody else wants it: a user handler
        # (e.g. checkpoint-on-preemption) or an event loop's wakeup fd wins.
        if threading.current_thread() is not threading.main_thread():
            return
        if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
            return
        reader, writer = socket.socketpair()
        writer.setblocking(False)
        previous = signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
        if previous != -1:
            signal.set_wakeup_fd(previous)
            reader.close()
            writer.close()
            return
        self._sockets = (reader, writer)
        signal.signal(signal.SIGTERM, lambda *_: self._terminated())
        os.register_at_fork(after_in_child=self._reset_in_child)
        threading.Thread(target=self._watch, args=(reader,), name="gpuscope-exit", daemon=True).start()

    def _watch(self, reader: socket.socket) -> None:
        while True:
            try:
                data = reader.recv(64)
            except OSError:
                return
            if not data:
                return
            if signal.SIGTERM in data:
                self._terminated()

    def _terminated(self) -> None:
        if os.getpid() != self._owner_pid:
            return
        self._record({"reason": "SIGTERM"})
        # Same outcome as the default SIGTERM action: stop now.
        os._exit(128 + signal.SIGTERM)

    def _excepthook(self, exc_type, exc, tb) -> None:
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        self._record({"reason": "exception", "error": f"{exc_type.__name__}: {message}"[:300]})
        (self._prev_excepthook or sys.__excepthook__)(exc_type, exc, tb)

    def _record(self, fields: dict[str, Any]) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        self._sink(
            {"type": "event", "event": "exit", **self._base, "ts": round(time.time(), 6),
             **fields, **self._position()}
        )

    def _reset_in_child(self) -> None:
        # Forked children (e.g. DataLoader workers) share the socket; a
        # SIGTERM to a worker must not look like one to this process.
        try:
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
        except ValueError:
            pass
