#!/usr/bin/env python
"""Download the base model (Qwen2.5-0.5B) and dataset (OpenAssistant/oasst1).

Reproducibility contract for the artifact: on a networked machine (e.g. Google
Colab) this fetches the exact assets we used from the Hugging Face Hub into
`assets/`.  In our own (offline) build box, the same assets were pre-populated
from a local Hub cache; this script is idempotent and skips anything already
present.  Datasets are referenced, not committed (see README).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import common  # noqa: E402

MODEL_REPO = "Qwen/Qwen2.5-0.5B"
DATASET_REPO = "OpenAssistant/oasst1"
# Pin the snapshots so a later upstream push cannot silently change the
# weights or parquet shards under a reproducer. These are the exact immutable
# commit SHAs used to build this artifact:
#   Qwen/Qwen2.5-0.5B    -> 060db6499f32faf8b98477b0a26969ef7d8b9987
#   OpenAssistant/oasst1 -> fdf72ae0827c1cda404aff25b6603abec9e3399b
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATASET_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"

CHECKSUMS_FILE = os.path.join(HERE, "CHECKSUMS.txt")


def have_model():
    return os.path.exists(os.path.join(common.MODEL_PATH, "model.safetensors"))


def have_data():
    return (os.path.exists(os.path.join(common.OASST1_DIR, "train.parquet")) and
            os.path.exists(os.path.join(common.OASST1_DIR, "validation.parquet")))


def download_model():
    from huggingface_hub import snapshot_download
    os.makedirs(common.MODEL_PATH, exist_ok=True)
    snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REVISION,
                      local_dir=common.MODEL_PATH,
                      allow_patterns=["*.json", "*.txt", "*.safetensors",
                                      "tokenizer*", "vocab*", "merges*"])
    print("model ->", common.MODEL_PATH)


def download_data():
    """Fetch the two OASST1 parquet splits.

    Split files are listed via the Hub API rather than hardcoding the
    hash-suffixed shard names, so the script survives upstream re-shards.
    """
    from huggingface_hub import HfApi, hf_hub_download
    import shutil
    os.makedirs(common.OASST1_DIR, exist_ok=True)
    files = HfApi().list_repo_files(DATASET_REPO, repo_type="dataset",
                                    revision=DATASET_REVISION)
    for split, dst in [("train", "train.parquet"),
                       ("validation", "validation.parquet")]:
        cands = [f for f in files
                 if f.startswith(f"data/{split}-") and f.endswith(".parquet")]
        if len(cands) != 1:
            raise RuntimeError(
                f"expected exactly one {split} parquet, found {cands}")
        p = hf_hub_download(repo_id=DATASET_REPO, filename=cands[0],
                            repo_type="dataset", revision=DATASET_REVISION)
        shutil.copy(p, os.path.join(common.OASST1_DIR, dst))
    print("data ->", common.OASST1_DIR)


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums():
    """Light post-download check: warn (never hard-fail) if a local file's
    sha256 disagrees with the recorded value in CHECKSUMS.txt."""
    if not os.path.exists(CHECKSUMS_FILE):
        return
    expected = {}
    with open(CHECKSUMS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            digest, rel = parts
            expected[rel] = digest
    for rel, want in expected.items():
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        got = _sha256(path)
        if got != want:
            print(f"[warn] checksum mismatch for {rel}:")
            print(f"         expected {want}")
            print(f"         got      {got}")


def main():
    if have_model():
        print("[skip] model already present at", common.MODEL_PATH)
    else:
        print("[fetch] downloading", MODEL_REPO)
        download_model()
    if have_data():
        print("[skip] dataset already present at", common.OASST1_DIR)
    else:
        print("[fetch] downloading", DATASET_REPO)
        download_data()
    verify_checksums()
    print("OK. Assets ready.")


if __name__ == "__main__":
    main()
