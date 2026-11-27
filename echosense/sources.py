
"""Where audio comes from: a simulator (no hardware), a real microphone, or a .wav file. All give read(n) -> n samples."""
import queue
import numpy as np
from . import config as C, synth
from .context import default_prior

SR = C.SR


class SimSource:
    """Endless simulated room. Follows the hourly routine; force() an activity or inject() an unusual event."""

    def __init__(self, seed=0, sharpen=1.0, dwell=(6, 12)):
        self.rng, self.sharpen, self.dwell = np.random.default_rng(seed), sharpen, dwell
        self.hour, self.forced, self.buf, self.act, self.left = None, None, np.zeros(0, np.float32), "empty", 0.0

    def set_hour(self, h):
        self.hour = None if h is None else int(h)

    def force(self, act):
        self.forced = act
        self._drop()

    def _drop(self, keep=0.1):
        self.buf = self.buf[:int(keep * SR)]

    def _routine(self):
        import time
        h = time.localtime().tm_hour if self.hour is None else self.hour
        p = default_prior(h) ** self.sharpen
        p /= p.sum()
        return C.ACTIVITIES[self.rng.choice(len(p), p=p)]

    def _fill(self, secs=2.0):
        if self.forced:
            self.act = self.forced
        elif self.left <= 0:
            self.act, self.left = self._routine(), self.rng.uniform(*self.dwell)

        self.left -= secs

        n = int(secs * SR)
        blk = synth.activity(self.act, self.rng, n)

        f = int(.008 * SR)
        blk[:f] *= np.linspace(0, 1, f)
        blk[-f:] *= np.linspace(1, 0, f)

        self.buf = np.concatenate([self.buf, blk])

    def inject(self, name):
        ev = synth.event(name, self.rng, int(1.8 * SR), pos=0)
        self._drop()

        while len(self.buf) < len(ev):
            self._fill()

        self.buf[:len(ev)] = np.clip(
            self.buf[:len(ev)] + ev,
            -1,
            1
        )

    def read(self, n):
        while len(self.buf) < n:
            self._fill()

        out, self.buf = self.buf[:n].copy(), self.buf[n:]
        return out


class MicSource:
    """
    Real microphone source.

    WO Mic Device 12 works at 48 kHz.
    EchoSense internally uses 16 kHz.

    Therefore:
        microphone: 48000 Hz
        ↓
        resample
        ↓
        EchoSense: 16000 Hz
    """

    def __init__(self, device=None):
        try:
            import sounddevice as sd
        except ImportError:
            raise SystemExit(
                "Real microphone needs: pip install sounddevice"
            )

        from scipy.signal import resample_poly

        self.q = queue.Queue()
        self.rest = np.zeros(0, np.float32)
        self.resample_poly = resample_poly

        # WO Mic WASAPI device works at 48 kHz.
        self.CAPTURE_SR = 48000

        # Keep the selected device exactly as supplied.
        self.device = device

        print(f"Opening microphone device: {device}")
        print(f"Capture sample rate: {self.CAPTURE_SR} Hz")
        print(f"EchoSense sample rate: {SR} Hz")

        self.stream = sd.InputStream(
            samplerate=self.CAPTURE_SR,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._callback
        )

        self.stream.start()

    def _callback(self, indata, frames, time_info, status):
        if status:
            print("Microphone status:", status)

        self.q.put(indata[:, 0].copy())

    def read(self, n):
        """
        Return exactly n samples at EchoSense's 16 kHz sample rate.
        """

        while len(self.rest) < n:

            # Get a block captured at 48 kHz.
            raw = self.q.get()

            # Convert 48 kHz -> 16 kHz.
            converted = self.resample_poly(
                raw,
                SR,
                self.CAPTURE_SR
            ).astype(np.float32)

            self.rest = np.concatenate([
                self.rest,
                converted
            ])

        out = self.rest[:n]
        self.rest = self.rest[n:]

        return out


class WavSource:
    """Loops a .wav file. (Read into RAM; nothing is written.)"""

    def __init__(self, path):
        from scipy.io import wavfile
        from scipy.signal import resample_poly

        sr, w = wavfile.read(path)

        original_dtype = w.dtype

        if original_dtype.kind == "i":
            w = w.astype(np.float32) / np.iinfo(original_dtype).max
        else:
            w = w.astype(np.float32)

        w = w.mean(1) if w.ndim > 1 else w

        if sr != SR:
            w = resample_poly(
                w,
                SR,
                sr
            ).astype(np.float32)

        self.w = w
        self.i = 0

    def read(self, n):
        idx = (
            np.arange(self.i, self.i + n)
            % len(self.w)
        )

        self.i = (
            self.i + n
        ) % len(self.w)

        return self.w[idx]


def make_source(kind, wav=None, device=None):
    return {
        "sim": lambda: SimSource(
            seed=int(__import__("time").time()) % 10000
        ),
        "mic": lambda: MicSource(device),
        "wav": lambda: WavSource(wav)
    }[kind]()
