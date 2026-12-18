"""Download the SkillCorner A-League 2024/25 open data to a local cache.

Usage:
    uv run python -m analytics_cup.data                 # everything (~1.9 GB)
    uv run python -m analytics_cup.data --skip-tracking  # everything but tracking (~95 MB)

Files mirror the layout of github.com/SkillCorner/opendata under DATA_DIR/raw.
Existing files are skipped, so re-running only fetches what is missing.
Body pose data is not downloaded.
"""

import argparse
import json
import os
from pathlib import Path

import requests
from tqdm import tqdm

REPO = "SkillCorner/opendata"
BRANCH = "master"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}"
LFS_URL = f"https://media.githubusercontent.com/media/{REPO}/{BRANCH}"  # tracking is in Git LFS

DATA_DIR = Path(os.environ.get("ANALYTICS_CUP_DATA", Path(__file__).resolve().parents[2] / "data"))
RAW_DIR = DATA_DIR / "raw"

AGGREGATES = [
    "data/aggregates/aus1league_physicalaggregates_20242025.csv",
    "data/aggregates/aus1league_obraggregates_20242025.csv",
    "data/aggregates/aus1league_passingaggregates_20242025.csv",
]
MATCH_FILES = ["match.json", "dynamic_events.csv", "phases_of_play.csv"]
TRACKING_FILE = "tracking_extrapolated.jsonl"


def local_path(repo_path: str) -> Path:
    """Where a file from the opendata repo lives in the local cache."""
    return RAW_DIR / repo_path.removeprefix("data/")


def match_path(match_id: int, kind: str) -> Path:
    """Local path of one match file, e.g. match_path(1886347, "tracking_extrapolated.jsonl")."""
    return local_path(f"data/matches/{match_id}/{match_id}_{kind}")


def download(repo_path: str, lfs: bool = False, retries: int = 3) -> Path:
    """Stream one file to disk, checking its size so a cut-off download is never cached."""
    dest = local_path(repo_path)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{LFS_URL if lfs else RAW_URL}/{repo_path}"
    tmp = dest.with_name(dest.name + ".part")

    for attempt in range(1, retries + 1):
        try:
            # identity encoding: Content-Length is then the real file size, so the check below is exact
            with requests.get(url, stream=True, timeout=60, headers={"Accept-Encoding": "identity"}) as r:
                r.raise_for_status()
                expected = int(r.headers.get("Content-Length", 0))
                written = 0
                with open(tmp, "wb") as f, tqdm(
                    total=expected or None, unit="B", unit_scale=True, desc=dest.name, leave=False
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        written += len(chunk)
                        bar.update(len(chunk))
            if expected and written != expected:
                raise IOError(f"got {written} of {expected} bytes")
            tmp.rename(dest)
            return dest
        except (requests.RequestException, IOError) as e:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"failed to download {url}: {e}") from e
            print(f"retrying {dest.name} ({attempt}/{retries}): {e}")


def match_ids() -> list[int]:
    """The 20 match ids, read from the repo's matches.json."""
    with open(download("data/matches.json")) as f:
        return [m["id"] for m in json.load(f)]


def download_all(skip_tracking: bool = False) -> None:
    for path in AGGREGATES:
        download(path)

    ids = match_ids()
    for match_id in tqdm(ids, desc="matches"):
        for kind in MATCH_FILES:
            download(f"data/matches/{match_id}/{match_id}_{kind}")
        if not skip_tracking:
            download(f"data/matches/{match_id}/{match_id}_{TRACKING_FILE}", lfs=True)

    total = sum(p.stat().st_size for p in RAW_DIR.rglob("*") if p.is_file())
    print(f"{len(ids)} matches in {RAW_DIR} ({total / 1e9:.2f} GB)")


# --- model-ready data (written by model.ipynb) ---

PROCESSED_DIR = DATA_DIR / "processed"


def load_vocab() -> dict:
    with open(PROCESSED_DIR / "vocab.json") as f:
        vocab = json.load(f)
    vocab["pid2idx"] = {int(k): v for k, v in vocab["pid2idx"].items()}  # JSON keys come back as str
    return vocab


def displacement_tables(vocab: dict, device=None) -> dict:
    """Class index -> displacement in metres, one table per head, built from vocab['bins'].

    player: [n*n, 2] (dx, dy); ball: [n*n, 2] (dx, dy); ball_z: [n] (dz).
    Decode a tensor of classes c with table[c].
    """
    import torch

    def offsets(b):  # bin index 0..n-1 -> metres, centre bin = 0
        return (torch.arange(b["n"], device=device) - b["n"] // 2) * b["width"]

    def xy_table(b):
        c = torch.arange(b["n"] ** 2, device=device)
        o = offsets(b)
        return torch.stack([o[c // b["n"]], o[c % b["n"]]], dim=-1)  # class = x_bin * n + y_bin

    bins = vocab["bins"]
    return {"player": xy_table(bins["player"]), "ball": xy_table(bins["ball"]), "ball_z": offsets(bins["ball_z"])}


def load_stage():
    import pandas as pd
    return pd.read_parquet(PROCESSED_DIR / "stage.parquet")


def get_split(df, vocab: dict, config):
    """Turn one split of stage.parquet into frame-indexed tensors.

    Relies on df being sorted by match, frame, slot with exactly K rows per frame.
    """
    import torch

    K = config.K

    def col(name, dtype):
        return torch.tensor(df[name].to_numpy(), dtype=dtype).view(-1, K)

    X = torch.tensor(df[vocab["feats"]].to_numpy(), dtype=torch.float32).view(-1, K, config.n_feats)
    y = torch.tensor(df[["y_xy", "y_z"]].to_numpy(), dtype=torch.long).view(-1, K, 2)

    frames_left = col("frames_left", torch.int64)[:, 0]
    starts = torch.nonzero(frames_left >= config.T).squeeze(1)  # windows that stay inside one segment

    return {
        "X": X,
        "y": y,
        "player": col("pidx", torch.long),
        "team": col("team_idx", torch.long),
        "role": col("role_idx", torch.long),
        "starts": starts,
    }


def get_batch(mconfig, tconfig, data: dict):
    """Sample tconfig.B windows of mconfig.T frames: every tensor becomes [B, T, ...]."""
    import torch

    starts = data["starts"]
    b = starts[torch.randint(len(starts), (tconfig.B,), device=starts.device)]
    bx = b[:, None] + torch.arange(mconfig.T, device=starts.device)  # [B, T] frame indices

    return {k: data[k][bx] for k in ("X", "y", "player", "team", "role")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-tracking", action="store_true", help="skip the ~1.8 GB of tracking files")
    download_all(skip_tracking=parser.parse_args().skip_tracking)
