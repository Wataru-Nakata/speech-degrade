"""Optional mono libopus transport, using its public C API."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache

import numpy as np

_RATE = 48000
_FRAME = _RATE // 50


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    try:
        api = ct.CDLL(find_library("opus") or "libopus.so.0")
    except OSError as exc:
        raise RuntimeError("The opus codec requires a system installation of libopus") from exc
    p, i = ct.c_void_p, ct.c_int
    api.opus_get_version_string.restype = ct.c_char_p
    api.opus_encoder_create.argtypes = [i, i, i, ct.POINTER(i)]
    api.opus_encoder_create.restype = p
    api.opus_decoder_create.argtypes = [i, i, ct.POINTER(i)]
    api.opus_decoder_create.restype = p
    api.opus_encoder_destroy.argtypes = api.opus_decoder_destroy.argtypes = [p]
    api.opus_encoder_destroy.restype = api.opus_decoder_destroy.restype = None
    api.opus_encoder_ctl.argtypes = [p, i]  # variadic control value
    api.opus_encode_float.argtypes = [p, p, i, p, i]
    api.opus_decode_float.argtypes = [p, p, i, p, i, i]
    return api


def transmit(x: np.ndarray, kbps: int, lost: np.ndarray, fec: bool) -> tuple[np.ndarray, dict]:
    """Encode one pre-roll packet so every loss flag maps to an aligned 20 ms of output."""
    if len(lost) != (x.size + _FRAME - 1) // _FRAME:
        raise ValueError("Expected one Opus loss flag per audio frame")
    api = _library()
    status = ct.c_int()
    enc = api.opus_encoder_create(_RATE, 1, 2048, ct.byref(status))  # OPUS_APPLICATION_VOIP
    if not enc:
        raise RuntimeError(f"Cannot create Opus encoder ({status.value})")
    try:
        delay = ct.c_int()
        for code, value in (
            (4002, ct.c_int(kbps * 1000)),
            (4012, ct.c_int(int(fec))),
            (4014, ct.c_int(10 if fec else 0)),
            (4027, ct.byref(delay)),
        ):
            if api.opus_encoder_ctl(enc, code, value):
                raise RuntimeError(f"Failed to set Opus control {code}")
        if not 0 <= delay.value < _FRAME:
            raise RuntimeError("Unexpected Opus encoder lookahead")
        packets = []
        samples = np.zeros((1 + len(lost), _FRAME), dtype=np.float32)
        start = _FRAME - delay.value
        samples.ravel()[start : start + x.size] = x
        payload = ct.create_string_buffer(4000)
        for frame in samples:
            n = api.opus_encode_float(enc, frame.ctypes.data, _FRAME, payload, len(payload))
            if not 0 < n <= len(payload):
                raise RuntimeError(f"Opus encode error ({n})")
            packets.append(payload[:n])
    finally:
        api.opus_encoder_destroy(enc)
    dec = api.opus_decoder_create(_RATE, 1, ct.byref(status))
    if not dec:
        raise RuntimeError(f"Cannot create Opus decoder ({status.value})")
    try:
        for i, packet in enumerate(packets):
            missing = i > 0 and lost[i - 1]
            # FEC can use only the next packet, and only when that packet arrived.
            recover = bool(fec and missing and i < len(lost) and not lost[i])
            if missing:
                packet = packets[i + 1] if recover else b""
            n = api.opus_decode_float(
                dec,
                ct.c_char_p(packet) if packet else None,
                len(packet),
                samples[i].ctypes.data,
                _FRAME,
                int(recover),
            )
            if n != _FRAME:
                raise RuntimeError(f"Opus decode error ({n})")
    finally:
        api.opus_decoder_destroy(dec)
    return samples[1:].ravel()[: x.size].astype(np.float64), dict(
        version=api.opus_get_version_string().decode("ascii"), lookahead=delay.value
    )
