# SPDX-License-Identifier: Apache-2.0
"""Sample CT and segmenter choices shared by the simulation modules.

Imports nothing that loads PyTorch, so the module widgets can use it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .runtime import RELEASE_URL

# Ungated chest CT, the same volume MONAI-Physio's tutorial 0 downloads.
CHEST_CT = {
    "sampleName": "Chest-CT",
    "uris": f"{RELEASE_URL}/Chest-CT.mha",
    "fileNames": "Chest-CT.mha",
    "nodeNames": "Chest-CT",
    "checksums": "SHA256:e05ba4271997130531ed6e31c817c441e5f06f41c51e6124e60df1a66c99c419",
    "loadFileType": "VolumeFile",
}

# Environment variable the cardiac worker reads the TotalSegmentator license from
# (cardiac_simulation_worker.LICENSE_ENVIRONMENT; the worker imports torch, so
# it is not imported here).
LICENSE_ENVIRONMENT = "MONAI_PHYSIO_TOTALSEGMENTATOR_LICENSE"

# The first is the default.
HEART_SEGMENTERS = (
    (
        "totalsegmentator-academic",
        "TotalSegmentator heartchambers_highres (academic license)",
    ),
    ("simpleware", "Simpleware Medical ASCardio (trained on)"),
    ("nvsegment", "NV-Segment-CTMR (approximate)"),
)
DEFAULT_HEART_SEGMENTER = HEART_SEGMENTERS[0][0]

# Segmenters of the aorta and its arch branches for the aortic flow; the first
# is the default (aorta_flow_worker.AORTA_SEGMENTERS holds the same keys).
AORTA_SEGMENTERS = (
    ("totalsegmentator", "TotalSegmentator total (open)"),
    ("nvsegment", "NV-Segment-CTMR (Tutorials 19-21)"),
)
DEFAULT_AORTA_SEGMENTER = AORTA_SEGMENTERS[0][0]

# TotalSegmentator's heartchambers_highres model, as its downloader names it.
TOTALSEGMENTATOR_HEART_MODEL = "Dataset301_heart_highres"


def totalsegmentator_home() -> Path:
    """TotalSegmentator's folder, as totalsegmentator.config.get_totalseg_dir
    finds it (not imported here: it imports torch)."""
    home = os.environ.get("TOTALSEG_HOME_DIR")
    return Path(home) if home else Path.home() / ".totalsegmentator"


def totalsegmentator_license_set() -> bool:
    """Whether a TotalSegmentator license is already set: in the environment
    variable the cardiac worker reads, or in TotalSegmentator's configuration,
    where 'totalseg_set_license' and earlier licensed runs store it. Its
    validity is checked by TotalSegmentator when the worker runs."""
    if os.environ.get(LICENSE_ENVIRONMENT, "").strip():
        return True
    try:
        config = json.loads(
            (totalsegmentator_home() / "config.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and bool(
        str(config.get("license_number") or "").strip()
    )


def totalsegmentator_heart_model_present() -> bool:
    """Whether TotalSegmentator has downloaded its heartchambers_highres model."""
    weights = os.environ.get("TOTALSEG_WEIGHTS_PATH")
    folder = Path(weights) if weights else totalsegmentator_home() / "nnunet/results"
    return folder.is_dir() and any(folder.glob(f"{TOTALSEGMENTATOR_HEART_MODEL}*"))
