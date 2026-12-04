"""TrackingBench on Hugging Face (uva-cv-lab/TrackingBench): download it and read its queries and ground truth."""
import json
from pathlib import Path

REPO = "uva-cv-lab/TrackingBench"


def download(local_dir=None, revision=None, video=False):
    """Download the dataset and return its folder: about 760 MB, or about 10 GB more with the video frames that the
    full-video protocol needs (`video=True`)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO, repo_type="dataset", revision=revision, local_dir=local_dir,
                                  ignore_patterns=None if video else ["video/*"]))


def _read(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def queries(root):
    """The 2,000 queries. Image paths are made absolute, and `images_present` says whether both images are on disk:
    the images of three TAPVid-3D sources are built locally (see the dataset's README)."""
    root = Path(root)
    rows = _read(root / "queries.jsonl")
    for row in rows:
        for key in ("reference_image", "target_image"):
            row[key] = str(root / row[key])
        row["images_present"] = Path(row["reference_image"]).exists() and Path(row["target_image"]).exists()
    return rows


def truth(root):
    return _read(Path(root) / "truth.jsonl")
