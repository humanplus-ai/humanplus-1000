"""Display the measured grid scale without altering calibration or signed inputs."""
from __future__ import annotations

import math
import sys


def _measurement(metric):
    if not isinstance(metric, dict):
        return "尺度误差=未记录"
    n = metric.get("views")
    if not isinstance(n, int) or n < 1:
        return "尺度误差=不可用（无有效观测）"
    try:
        pitch = float(metric["expected_square_size_m"]) * 1000
        estimated = float(metric["reconstructed_square_size_m"]) * 1000
        error = float(metric["relative_error"])
        if (not all(map(math.isfinite, (pitch, estimated, error)))
                or min(pitch, estimated) <= 0 or error < 0):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        return f"{n}帧 尺度误差=不可用"
    return (f"{n}帧 标称格长={pitch:.2f}mm 重建格长={estimated:.3f}mm "
            f"尺度误差={error:.4%}")


def log_scale(session, stage, source, *, full=None, evaluation=None, split=False,
              check=None, limit=None):
    """Keep stdout available for CLI JSON. 'Full' means shared board views only."""
    fields = [f"[V1.5][棋盘尺度][{stage}] {session} {source}"]
    if full is not None:
        fields.append("全部共同帧 " + _measurement(full.get("board_metric_scale")))
    if split and evaluation is not None:
        fields.append("比较帧 " + _measurement(evaluation.get("board_metric_scale")))
    elif evaluation is not None:
        fields.append("比较帧与全部共同帧相同")
    if isinstance(check, dict) and (not full or check.get("validation") in ("held_out", "session_sample")):
        label = "额外抽检" if check.get("validation") in ("held_out", "session_sample") else "签发复核"
        fields.append(label + " " + _measurement(check.get("board_metric_scale")))
    if len(fields) == 1:
        fields.append("尺度误差=未记录")
    if limit is not None:
        fields.append(f"尺度上限={limit:.2%}")
    print(" | ".join(fields), file=sys.stderr, flush=True)


def log_signed_scale(session, stage, manifest):
    """Only display a verified manifest. Old packages may have no scale evidence."""
    selection = manifest.get("stereo_selection") or {}
    log_scale(session, stage, selection.get("winner", "历史参数"),
              full=selection.get("full"), evaluation=selection.get("evaluation"),
              split=selection.get("independent_split", False),
              check=manifest.get("baseline_validation"),
              limit=selection.get("limits", {}).get("scale"))
