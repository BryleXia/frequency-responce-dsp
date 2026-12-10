"""Minimum-phase FIR impulse response design and 32-bit float stereo WAV I/O."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def design_minimum_phase_ir(
    freq: np.ndarray,
    gain_db: np.ndarray,
    fs: int = 48000,
    n_fft: int = 65536,
    refine: bool = True,
) -> np.ndarray:
    """Design a minimum-phase FIR impulse response whose magnitude matches
    *gain_db* sampled at *freq* (Hz), for use with APO's Convolution command.

    Classic cepstral method (Oppenheim & Schafer): real cepstrum of the
    magnitude, causal fold, exponentiate back.  With ``refine`` (default) a
    second pass compensates the residual cepstral error.
    """
    if len(freq) != len(gain_db):
        raise ValueError("freq and gain_db must have the same length.")
    if np.any(np.diff(freq) <= 0):
        raise ValueError("freq must be strictly increasing.")

    def build(gain: np.ndarray) -> np.ndarray:
        bin_freq = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        inside = (bin_freq >= freq[0]) & (bin_freq <= freq[-1])
        mag_db = np.zeros_like(bin_freq)
        mag_db[inside] = np.interp(np.log10(bin_freq[inside]), np.log10(freq), gain)
        mag = 10 ** (mag_db / 20)

        log_mag_half = np.log(mag)
        log_mag = np.concatenate([log_mag_half, log_mag_half[-2:0:-1]])
        cep = np.fft.ifft(log_mag).real

        cep_mp = np.zeros(n_fft)
        cep_mp[0] = cep[0]
        cep_mp[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
        cep_mp[n_fft // 2] = cep[n_fft // 2]

        return np.fft.ifft(np.exp(np.fft.fft(cep_mp))).real

    ir = build(gain_db)
    if not refine:
        return ir
    err = ir_magnitude_db(ir, freq, fs) - gain_db
    ir_refined = build(gain_db - err)
    err_refined = ir_magnitude_db(ir_refined, freq, fs) - gain_db
    return ir_refined if np.abs(err_refined).max() <= np.abs(err).max() else ir


def ir_magnitude_db(ir: np.ndarray, freq: np.ndarray, fs: int) -> np.ndarray:
    """Magnitude response (dB) of an IR, sampled at *freq* Hz."""
    spec = np.abs(np.fft.rfft(ir))
    bin_freq = np.fft.rfftfreq(len(ir), d=1.0 / fs)
    return 20 * np.log10(np.maximum(np.interp(freq, bin_freq, spec), 1e-10))


def write_stereo_ir_wav(
    path: Path, ir_l: np.ndarray, ir_r: np.ndarray, fs: int
) -> float:
    """Write a stereo 32-bit float WAV impulse response for APO's Convolution.

    Written without normalization (32-bit float handles amplitudes > 1.0);
    returns the peak amplitude across both channels.
    """
    if len(ir_l) != len(ir_r):
        raise ValueError("ir_l and ir_r must have the same length.")
    interleaved = np.empty(len(ir_l) * 2, dtype="<f4")
    interleaved[0::2] = ir_l
    interleaved[1::2] = ir_r
    payload = interleaved.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(payload), b"WAVE",
        b"fmt ", 16, 3, 2, fs, fs * 8, 8, 32,
        b"data", len(payload),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(header)
        fp.write(payload)
    return max(float(np.max(np.abs(ir_l))), float(np.max(np.abs(ir_r))))


def read_ir_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read back a 32-bit float WAV written by :func:`write_stereo_ir_wav`.

    Returns ``(channels x samples array, sample rate)``.
    """
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {path}")
    fmt_body = None
    data = None
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            audio_format, channels, rate, _byte_rate, _align, bits = struct.unpack(
                "<HHIIHH", body[:16]
            )
            if audio_format != 3 or bits != 32:
                raise ValueError(
                    f"Expected 32-bit float WAV, got format {audio_format}/{bits}-bit in {path}"
                )
            fmt_body = (channels, rate)
        elif chunk_id == b"data":
            data = body
        pos += 8 + chunk_size + (chunk_size & 1)
    if fmt_body is None or data is None:
        raise ValueError(f"fmt/data chunk missing in {path}")
    channels, rate = fmt_body
    samples = np.frombuffer(data, dtype="<f4").reshape(-1, channels)
    return samples.T.copy(), rate
