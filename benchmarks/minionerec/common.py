# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam settings and checks of the prepared inputs.

Nothing here imports PyTorch or vLLM-GR, so code that runs without them can use it.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.minionerec import upstream

BEAM_WIDTH = 50
DECODE_STEPS = 3


def check_model(model_dir: Path, prepared: Mapping[str, Any]) -> None:
    """Check the file allowlist, the prepared config and the pinned weights before startup."""
    category = prepared.get("category")
    if not isinstance(category, str) or category not in upstream.WEIGHTS_SHA256:
        raise SystemExit(f"unknown category {category!r} in prepare.json")
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise SystemExit(f"{model_dir} must be a real directory written by prepare.py")
    allowed = frozenset(upstream.CHECKPOINT_FILES)
    unexpected = sorted(
        entry.name
        for entry in model_dir.iterdir()
        if entry.name not in allowed or not entry.is_file()
    )
    if unexpected:
        raise SystemExit(f"{model_dir} has unexpected entries: {', '.join(unexpected)}")
    config_path = model_dir / "config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise SystemExit(f"{config_path} must be a regular file written by prepare.py")
    digests = prepared.get("digests")
    expected = digests.get("config") if isinstance(digests, Mapping) else None
    config = config_path.read_bytes()
    if expected != "sha256:" + hashlib.sha256(config).hexdigest():
        raise SystemExit(
            f"{config_path} digest does not match prepare.json. Run prepare.py in a fresh work folder."
        )
    if json.loads(config).get("use_cache", True) is None:
        raise SystemExit(f"{config_path} leaves use_cache null")
    weights_path = model_dir / "model.safetensors"
    if not weights_path.is_file():
        raise SystemExit(f"{weights_path} is missing")
    digest = upstream.file_sha256(weights_path)
    expected = digests.get("weights") if isinstance(digests, Mapping) else None
    if expected != f"sha256:{digest}":
        raise SystemExit(
            f"{weights_path} digest sha256:{digest} does not match prepare.json ({expected!r})"
        )
    if digest != upstream.WEIGHTS_SHA256[category]:
        raise SystemExit(
            f"{weights_path} has SHA-256 {digest}: not the pinned"
            f" {upstream.HF_REPO}@{upstream.HF_REVISION} weights"
        )


def load_prompts(prompts_path: Path, prepared: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read ``prompts.json`` once, verify its digest against ``prepare.json``, and check row IDs."""
    raw = prompts_path.read_bytes()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    digests = prepared.get("digests")
    expected = digests.get("prompts") if isinstance(digests, Mapping) else None
    if not isinstance(expected, str) or digest != expected:
        raise SystemExit(
            f"{prompts_path} digest {digest} does not match prepare.json ({expected!r})"
        )
    document = json.loads(raw)
    if not isinstance(document, Mapping) or document.get("category") != prepared.get("category"):
        category = document.get("category") if isinstance(document, Mapping) else None
        raise SystemExit(
            f"{prompts_path} category {category!r} does not match"
            f" prepare.json ({prepared.get('category')!r})"
        )
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{prompts_path} must hold a non-empty 'rows' list")
    if "rows" in prepared and (type(prepared["rows"]) is not int or len(rows) != prepared["rows"]):
        raise SystemExit(
            f"{prompts_path} has {len(rows)} rows, expected {prepared['rows']!r} from prepare.json"
        )
    for i, entry in enumerate(rows):
        row_id = entry.get("row") if isinstance(entry, Mapping) else None
        if type(row_id) is not int or row_id != i:
            raise SystemExit(f"{prompts_path} entry {i} has row {row_id!r}, expected {i}")
    return rows
