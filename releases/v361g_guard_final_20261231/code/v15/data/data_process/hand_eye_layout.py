"""Session-local lens routing. Only use the prepared (already oriented) stereo document."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def physical_left_half(stereo: dict) -> int:
    """Return the actual frame half, never a device default or a second orientation flip."""
    def pair(name):
        layout = stereo.get(name)
        if not isinstance(layout, dict):
            raise ValueError(f"Missing stereo {name}")
        halves = (layout.get("left_half"), layout.get("right_half"))
        if any(type(i) is not int for i in halves) or halves not in ((0, 1), (1, 0)):
            raise ValueError(f"Invalid {name} stereo halves: {halves}")
        return halves

    eyes = pair("eye_layout")
    if "slam" in stereo and pair("slam") != eyes:
        raise ValueError("SLAM and eye_layout disagree about physical left")
    return eyes[0]


def read_left_half(processed: Path) -> int:
    return physical_left_half(json.loads((processed / "stereo_calibration.json").read_bytes()))


def verify_left_camera(camera: dict, half: int) -> None:
    """The body-to-camera transform and image observations must share a lens."""
    if (type(camera.get("eye_index")) is not int or camera["eye_index"] != half
            or camera.get("eye") != "left"
            or camera.get("intrinsics", {}).get("physical_eye") != "left"):
        raise ValueError(f"Step 07 must use calibrated physical left half {half}. "
                         "Regenerate camera_smpl_calibration and dependent outputs.")


def verified_track_half(processed: Path, stereo: dict | None = None) -> int:
    """Reject stale right-camera tracks even when restoring a later step from disk."""
    raw = (processed / "stereo_calibration.json").read_bytes()
    document = json.loads(raw)
    half = physical_left_half(document)
    if stereo is not None and physical_left_half(stereo) != half:
        raise ValueError("Stereo layout changed during export")
    stamp = json.loads((processed / "hamer_detector.json").read_bytes())
    if (stamp.get("mode") != "vidihand2" or type(stamp.get("half_index")) is not int
            or stamp["half_index"] != half
            or stamp.get("calibration_sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("ViDiHand2 lens or calibration mismatch. Regenerate Step 11 tracks.")
    return half
