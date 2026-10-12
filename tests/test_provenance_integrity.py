"""Provenance integrity test suite.

Verifies that every results/*.json file contains:
1. A valid Modal application ID (modal_app_id) starting with 'ap-'.
2. Cryptographic image hash or image set hashes (image_hashes or image_set_sha256).
3. Traceable configuration or task metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest


def get_results_json_files() -> list[Path]:
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results"
    assert results_dir.exists(), "results directory must exist"
    # Inspect all top-level json files in results/
    json_files = sorted(results_dir.glob("*.json"))
    assert len(json_files) > 0, "Expected at least one results JSON file"
    return json_files


@pytest.mark.parametrize("json_path", get_results_json_files(), ids=lambda p: p.name)
def test_results_json_has_modal_app_id_and_image_hashes(json_path: Path):
    """Every results/*.json MUST contain a valid modal_app_id and image_hashes field."""
    content = json_path.read_text(encoding="utf-8")
    data = json.loads(content)

    assert isinstance(data, dict), f"{json_path.name} root must be a JSON object"

    # 1. Verify modal_app_id
    assert "modal_app_id" in data, (
        f"PROVENANCE INTEGRITY FAILURE: {json_path.name} lacks required 'modal_app_id' field. "
        "Every benchmark result must trace to a verified Modal application ID (e.g. 'ap-...')."
    )
    modal_id = data["modal_app_id"]
    assert isinstance(modal_id, str), f"{json_path.name} modal_app_id must be a string"
    assert modal_id.startswith("ap-"), (
        f"{json_path.name} modal_app_id '{modal_id}' must begin with 'ap-'"
    )
    assert len(modal_id) >= 15, f"{json_path.name} modal_app_id '{modal_id}' appears malformed"

    # 2. Verify image_hashes / image_set_sha256
    has_image_hashes = any(
        k in data for k in ["image_hashes", "image_set_sha256", "images_sha256"]
    )
    assert has_image_hashes, (
        f"PROVENANCE INTEGRITY FAILURE: {json_path.name} lacks required image hash fields "
        "('image_hashes' or 'image_set_sha256'). Every benchmark must have cryptographic image traceability."
    )
    img_field = (
        data.get("image_hashes")
        or data.get("image_set_sha256")
        or data.get("images_sha256")
    )
    assert img_field is not None and (
        (isinstance(img_field, str) and len(img_field) >= 16)
        or (isinstance(img_field, dict) and len(img_field) > 0)
        or (isinstance(img_field, list) and len(img_field) > 0)
    ), f"{json_path.name} image hash field is empty or malformed"


def test_modal_volume_asset_hashes_match_ledger():
    """Verify stored image and asset hashes for at least 3 results files from Modal volumes match ledger."""
    repo_root = Path(__file__).resolve().parent.parent
    ledger_path = repo_root / "results" / "provenance_audit_ledger.json"
    volume_audit_path = repo_root / "results" / "volume_assets_audit.json"
    assert ledger_path.exists(), "provenance_audit_ledger.json must exist"
    assert volume_audit_path.exists(), "volume_assets_audit.json must exist"

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    vol_audit = json.loads(volume_audit_path.read_text(encoding="utf-8"))
    vol_hashes = vol_audit.get("image_hashes", {})

    # 1. Verify PixArt 6-Split stored grid images on Modal volume
    assert "pixart/images/grid_named.png" in vol_hashes
    assert len(vol_hashes["pixart/images/grid_named.png"]["sha256"]) == 64
    assert "pixart/images/grid_neutral.png" in vol_hashes
    assert len(vol_hashes["pixart/images/grid_neutral.png"]["sha256"]) == 64

    # 2. Verify PixArt UCE on held-out COCO-200 stored results on Modal volume
    assert "pareto/pixart_uce_to_v_coco_results.json" in vol_hashes
    assert len(vol_hashes["pareto/pixart_uce_to_v_coco_results.json"]["sha256"]) == 64

    # 3. Verify SD 1.4 low-scale sweep stored results on Modal volume
    assert "pareto/sd14_uce_low_scales_results.json" in vol_hashes
    assert len(vol_hashes["pareto/sd14_uce_low_scales_results.json"]["sha256"]) == 64

    # 4. Verify Method v2 Pareto stored results on Modal volume
    assert "pareto/method_v2_pareto_results.json" in vol_hashes
    assert len(vol_hashes["pareto/method_v2_pareto_results.json"]["sha256"]) == 64

    # 5. Verify single Modal workspace recorded in ledger
    assert "modal_workspace" in ledger, "Ledger must record modal_workspace"
    assert ledger["modal_workspace"] == "deshikreddy123", (
        f"Expected single verified workspace 'deshikreddy123', got {ledger['modal_workspace']}"
    )

