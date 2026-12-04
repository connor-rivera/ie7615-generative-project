"""Get the cleaned val2017 JPEGs anywhere (Mac checkout or a fresh Colab VM), verified.

manifests/val2017_sha256.json records the SHA-256 of every original JPEG in the cleaned set
(4,785 files, computed on the Mac's verified download, 2026-12-03). ensure_images() checks the
local copy against it and downloads any missing or corrupt file from COCO's official server
(the same endpoint Notebook 07 used), so nothing needs uploading to Colab.

  python -m src.m3.coco_images record     # (re)write the hash manifest from val2017/
  python -m src.m3.coco_images check      # verify / fetch every cleaned image
"""
import hashlib
import json
import sys
import time

from src.data import IMG_DIR, MANIFEST_DIR, load_manifest

HASHES = MANIFEST_DIR / "val2017_sha256.json"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{}"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def record():
    entries = load_manifest()["images"]
    h = {e["file_name"]: _sha((IMG_DIR / e["file_name"]).read_bytes()) for e in entries}
    HASHES.write_text(json.dumps({"source": "COCO val2017 originals (images.cocodataset.org)",
                                  "n": len(h), "sha256": h}, indent=0))
    print(f"recorded {len(h)} hashes -> {HASHES}")


def ensure_images(image_ids=None, retries=3):
    """Verify (and fetch if needed) the JPEGs for these image_ids (default: whole cleaned set)."""
    import requests
    want = json.loads(HASHES.read_text())["sha256"]
    entries = load_manifest()["images"]
    if image_ids is not None:
        ids = set(image_ids)
        entries = [e for e in entries if e["image_id"] in ids]
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for e in entries:
        p = IMG_DIR / e["file_name"]
        if p.exists() and _sha(p.read_bytes()) == want[e["file_name"]]:
            continue
        for k in range(retries):
            try:
                r = requests.get(COCO_URL.format(e["file_name"]), timeout=(15, 60))
                r.raise_for_status()
                if _sha(r.content) != want[e["file_name"]]:
                    raise ValueError("hash mismatch")
                p.write_bytes(r.content)
                fetched += 1
                break
            except Exception as err:  # noqa: BLE001 - retried, then raised
                if k == retries - 1:
                    raise RuntimeError(f"could not fetch {e['file_name']}: {err}") from err
                time.sleep(2 * (k + 1))
    print(f"{len(entries)} images verified ({fetched} downloaded)")
    return fetched


if __name__ == "__main__":
    {"record": record, "check": ensure_images}.get(sys.argv[1] if len(sys.argv) > 1 else "",
                                                   lambda: sys.exit(__doc__))()
