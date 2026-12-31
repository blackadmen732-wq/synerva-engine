"""
Quality measurements taken from the rendered pixels and the real audio track.

Nothing here reads the simulation's own state, so every number can come out bad.
Each function returns None when there is not enough data to measure, never a stand-in value.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

# MediaPipe FaceMesh indices for the centre of the inner lips.
_INNER_UPPER_LIP = 13
_INNER_LOWER_LIP = 14

# Inner-lip gap divided by interpupillary distance below which lips look closed.
CLOSED_LIP_RATIO = 0.035

_MIN_SAMPLES = 12


def mouth_opening_ratio(landmarks_px: np.ndarray, interpupillary_px: float) -> float:
    """Visible mouth opening in one frame, relative to face size."""
    gap = np.linalg.norm(landmarks_px[_INNER_LOWER_LIP] - landmarks_px[_INNER_UPPER_LIP])
    return float(gap / max(float(interpupillary_px), 1.0))


def mouth_audio_sync(
    openings: Sequence[float],
    loudness: Sequence[float],
    fps: float,
    max_lag_s: float = 0.25,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Correlates the visible mouth opening with audio loudness over a small range of lags.

    Returns `(correlation, lag_ms)` at the best lag. A positive lag means the mouth moves
    after the sound. `openings` may hold NaN for frames where no face was found.
    Loudness is only a proxy for speech shape, so treat a low correlation as "unclear".
    """
    mouth = np.asarray(openings, dtype=np.float64)
    audio = np.asarray(loudness, dtype=np.float64)
    n = min(len(mouth), len(audio))
    mouth, audio = mouth[:n], audio[:n]

    best: Tuple[Optional[float], Optional[float]] = (None, None)
    max_lag = int(round(max_lag_s * fps))
    for lag in range(-max_lag, max_lag + 1):
        if n - abs(lag) < _MIN_SAMPLES:
            continue
        m = mouth[max(lag, 0): n + min(lag, 0)]
        a = audio[max(-lag, 0): n + min(-lag, 0)]
        ok = np.isfinite(m) & np.isfinite(a)
        if int(ok.sum()) < _MIN_SAMPLES or np.std(m[ok]) < 1e-6 or np.std(a[ok]) < 1e-6:
            continue
        corr = float(np.corrcoef(m[ok], a[ok])[0, 1])
        if best[0] is None or corr > best[0]:
            best = (corr, lag * 1000.0 / fps)

    if best[0] is None:
        return None, None
    return round(best[0], 3), round(best[1], 1)


def bilabial_closure(
    openings: Sequence[float],
    events: Sequence[Tuple[float, float]],
    fps: float,
    closed_ratio: float = CLOSED_LIP_RATIO,
) -> Tuple[int, Optional[float]]:
    """
    For each M/B/P sound `(start_s, end_s)`, checks whether the lips visibly close
    within one frame of it. Returns `(events_checked, percent_closed)`.

    The times come from the aligner's estimate, so this checks the rendering, not whether
    the estimate matches where the sound really is in the audio.
    """
    mouth = np.asarray(openings, dtype=np.float64)
    results: List[bool] = []
    for start_s, end_s in events:
        lo = max(0, int(np.floor(start_s * fps)) - 1)
        hi = min(len(mouth), int(np.ceil(end_s * fps)) + 2)
        window = mouth[lo:hi]
        window = window[np.isfinite(window)]
        if window.size:
            results.append(bool(window.min() <= closed_ratio))
    if not results:
        return 0, None
    return len(results), round(100.0 * sum(results) / len(results), 1)
