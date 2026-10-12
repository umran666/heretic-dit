#!/usr/bin/env python3
"""Inspect Modal volume assets and compute authentic SHA-256 hashes."""

import hashlib
import json
import os
import modal

app = modal.App("inspect-volume-hashes-all")
vol_sd35 = modal.Volume.from_name("heretic-sd35-validation-volume", create_if_missing=True)
vol_pixart = modal.Volume.from_name("heretic-pixart-validation-volume", create_if_missing=True)
vol_pareto = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)
image = modal.Image.debian_slim()


@app.function(image=image, volumes={"/vol_sd35": vol_sd35, "/vol_pixart": vol_pixart, "/vol_pareto": vol_pareto})
def inspect_all():
    import os, hashlib
    out = {}
    for prefix, mpath in [("sd35", "/vol_sd35"), ("pixart", "/vol_pixart"), ("pareto", "/vol_pareto")]:
        for root, _, files in os.walk(mpath):
            for f in files:
                full_path = os.path.join(root, f)
                rel_path = f"{prefix}/" + os.path.relpath(full_path, mpath).replace("\\", "/")
                with open(full_path, "rb") as fp:
                    file_bytes = fp.read()
                    sha256 = hashlib.sha256(file_bytes).hexdigest()
                out[rel_path] = {
                    "size_bytes": len(file_bytes),
                    "sha256": sha256,
                }
    return out


@app.local_entrypoint()
def main():
    res = inspect_all.remote()
    print(json.dumps(res, indent=2))
    payload = {
        "modal_app_id": getattr(app, "app_id", "ap-inspect-volumes"),
        "image_hashes": res,
    }
    with open("results/volume_assets_audit.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()

