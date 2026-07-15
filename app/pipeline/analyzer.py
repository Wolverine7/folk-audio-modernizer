from pathlib import Path

import numpy as np
import librosa
from loguru import logger


def analyze_audio(file_path: Path) -> dict:
    """Analyze audio file and return detailed metrics."""
    logger.info(f"[ANALYZER] Analyzing: {file_path}")

    audio, sr = librosa.load(str(file_path), sr=None, mono=True, dtype=np.float32)
    duration = len(audio) / sr

    return {
        "file": file_path.name,
        "duration_seconds": round(duration, 2),
        "sample_rate": sr,
        **_loudness_metrics(audio),
        **_spectral_metrics(audio, sr),
        **_rhythm_metrics(audio, sr),
        **_quality_assessment(audio, sr),
    }


def _loudness_metrics(audio: np.ndarray) -> dict:
    """RMS, peak, dynamic range, crest factor."""
    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))
    rms_db = 20 * np.log10(rms + 1e-10)
    peak_db = 20 * np.log10(peak + 1e-10)

    # Dynamic range via RMS of windowed segments
    frame_length = 2048
    hop_length = 512
    rms_frames = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    rms_frames_db = 20 * np.log10(rms_frames + 1e-10)
    dynamic_range = float(np.max(rms_frames_db) - np.percentile(rms_frames_db, 10))

    return {
        "loudness": {
            "rms_db": round(float(rms_db), 2),
            "peak_db": round(float(peak_db), 2),
            "crest_factor_db": round(float(peak_db - rms_db), 2),
            "dynamic_range_db": round(dynamic_range, 2),
        }
    }


def _spectral_metrics(audio: np.ndarray, sr: int) -> dict:
    """Spectral centroid, bandwidth, rolloff, flatness."""
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=audio)[0]

    return {
        "spectral": {
            "centroid_hz": round(float(np.mean(centroid)), 1),
            "bandwidth_hz": round(float(np.mean(bandwidth)), 1),
            "rolloff_hz": round(float(np.mean(rolloff)), 1),
            "flatness": round(float(np.mean(flatness)), 5),
            "brightness": _brightness_label(float(np.mean(centroid))),
        }
    }


def _rhythm_metrics(audio: np.ndarray, sr: int) -> dict:
    """Tempo and beat strength."""
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
    beat_strength = float(np.mean(onset_env))

    tempo_val = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    return {
        "rhythm": {
            "tempo_bpm": round(tempo_val, 1),
            "beat_strength": round(beat_strength, 3),
            "num_beats": int(len(beats)),
        }
    }


def _quality_assessment(audio: np.ndarray, sr: int) -> dict:
    """Noise floor, clipping, and overall quality suggestions."""
    suggestions = []

    # Check for clipping
    clip_threshold = 0.99
    clipped_samples = np.sum(np.abs(audio) >= clip_threshold)
    clip_pct = (clipped_samples / len(audio)) * 100

    if clip_pct > 0.1:
        suggestions.append(f"Clipping detected ({clip_pct:.2f}% of samples) — reduce gain")

    # Noise floor estimate (from quietest 10% of RMS frames)
    rms_frames = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    rms_frames_db = 20 * np.log10(rms_frames + 1e-10)
    noise_floor = float(np.percentile(rms_frames_db, 10))

    if noise_floor > -40:
        suggestions.append(f"High noise floor ({noise_floor:.1f} dB) — consider additional denoising")

    # Dynamic range
    dynamic_range = float(np.max(rms_frames_db) - noise_floor)
    if dynamic_range < 10:
        suggestions.append("Low dynamic range — audio may sound flat or over-compressed")
    elif dynamic_range > 50:
        suggestions.append("Very wide dynamic range — consider light compression")

    # Spectral balance
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)[0]))
    if centroid < 1000:
        suggestions.append("Audio sounds dark/muddy — consider boosting high frequencies")
    elif centroid > 4000:
        suggestions.append("Audio sounds harsh/bright — consider reducing high frequencies")

    # Zero crossing rate (can indicate noise)
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(audio)[0]))
    if zcr > 0.15:
        suggestions.append("High zero-crossing rate — possible noise or distortion artifacts")

    if not suggestions:
        suggestions.append("Audio quality looks good — no major issues detected")

    return {
        "quality": {
            "noise_floor_db": round(noise_floor, 2),
            "clipping_percent": round(clip_pct, 3),
            "zero_crossing_rate": round(zcr, 5),
            "suggestions": suggestions,
        }
    }


def _brightness_label(centroid_hz: float) -> str:
    if centroid_hz < 1500:
        return "dark"
    elif centroid_hz < 2500:
        return "warm"
    elif centroid_hz < 3500:
        return "balanced"
    elif centroid_hz < 4500:
        return "bright"
    else:
        return "harsh"
