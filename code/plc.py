"""Laptop / PLC / robot contract. Pure in-memory endpoints. No field IO."""

from dataclasses import dataclass
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Belt:
    """Process stop only. Real PLC must independently monitor drive and interlocks."""

    def __init__(self):
        self.request = None
        self.ack = None
        self.zero = None
        self.settled = False
        self.writes = 0
        self.fault = False
        self.clear = False

    def stop(self, t):
        if self.request is None:
            self.request = t
            self.writes += 1

    def sample(self, t, drive_ack, speed_mm_s, healthy=True):
        if self.request is None:
            return False
        if (
            self.fault
            or not healthy
            or not np.isfinite(speed_mm_s)
            or (self.zero is None and t - self.request > 1.5)
            or (self.ack is not None and not drive_ack)
        ):
            self.fault = True
            raise ValueError("Stop timeout or drive fault")
        if drive_ack and self.ack is None:
            self.ack = t
        if drive_ack and abs(speed_mm_s) < 1.0:
            if self.zero is None:
                self.zero = t
        else:
            if self.zero is not None:
                self.fault = True
                raise ValueError("Belt restarted")
        self.settled = self.zero is not None and t - self.zero >= 0.30
        return self.settled

    def finish(self, placed, clear):
        require(
            not self.fault
            and self.settled
            and self.zero is not None
            and placed
            and clear,
            "Keep stop latched",
        )
        self.clear = True  # permission only. New cycle requires external reset.
