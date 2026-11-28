"""Turn the raw PhysioNet Sleep-Accel files into one row per 30-second interval.

Dataset: Walch et al. (2019), "Motion and heart rate from a wrist-worn wearable and
labeled sleep from polysomnography", PhysioNet v1.0.0 (ODC-By 1.0 license).
https://physionet.org/content/sleep-accel/1.0.0/

Raw files (all timestamps are seconds since the start of the lab recording):
  motion/<id>_acceleration.txt   time, x, y, z acceleration (g), ~50 Hz
  heart_rate/<id>_heartrate.txt  time, heart rate (beats/min), irregular, every few seconds
  labels/<id>_labeled_sleep.txt  time, stage (-1 unscored, 0 wake, 1 N1, 2 N2, 3 N3, 5 REM)

Output: data/processed/epochs.csv, one row per scored-or-unscored 30-s interval:
  subject      participant ID (string)
  t_start      interval start, seconds since lab recording started
  hours        t_start / 3600 (time into the night, hours)
  stage        lab sleep stage (-1 = unscored)
  wake         1 if lab-scored awake (stage 0), 0 if asleep (1-5), NaN if unscored
  n_acc        number of acceleration samples in the interval
  motion_sd    SD of acceleration magnitude sqrt(x^2+y^2+z^2) within the interval (g)
  n_hr         number of heart-rate readings in the interval
  hr           median heart rate in the interval (beats/min)

Usage:
  python src/preprocess.py            # build epochs.csv from data/raw/
  python src/preprocess.py --download # download + unzip the PhysioNet ZIP first (~550 MB)
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "epochs.csv"
ZIP_URL = (
    "https://physionet.org/static/published-projects/sleep-accel/"
    "motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0.zip"
)
EPOCH = 30  # seconds


def download(raw_dir: Path = RAW) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zpath = raw_dir / "sleep-accel.zip"
    if not zpath.exists():
        print(f"Downloading {ZIP_URL} -> {zpath} (~550 MB)...")
        urllib.request.urlretrieve(ZIP_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw_dir)


def find_dataset_dir(raw_dir: Path = RAW) -> Path:
    """Return the folder that contains labels/, motion/ and heart_rate/."""
    hits = [p.parent for p in raw_dir.rglob("labels") if p.is_dir()]
    if not hits:
        sys.exit(f"No labels/ folder under {raw_dir}. Run: python src/preprocess.py --download")
    return hits[0]


def read_numeric(path: Path, names: list[str]) -> pd.DataFrame:
    """Read a headerless numeric text file. Labels/motion are space-separated, HR/steps comma-separated."""
    with path.open() as f:
        sep = "," if "," in f.readline() else " "
    df = pd.read_csv(path, sep=sep, header=None, names=names, skipinitialspace=True)
    return df.apply(pd.to_numeric, errors="coerce").dropna()


def epoch_index(times: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Index of the 30-s interval each timestamp falls in (-1 if outside every interval)."""
    idx = np.searchsorted(starts, times, side="right") - 1
    inside = (idx >= 0) & (times < starts[np.clip(idx, 0, None)] + EPOCH)
    return np.where(inside, idx, -1)


def process_subject(ds: Path, sid: str) -> pd.DataFrame:
    lab = read_numeric(ds / "labels" / f"{sid}_labeled_sleep.txt", ["t", "stage"])
    lab = lab.sort_values("t").reset_index(drop=True)
    starts = lab["t"].to_numpy(float)

    acc = read_numeric(ds / "motion" / f"{sid}_acceleration.txt", ["t", "x", "y", "z"])
    acc["mag"] = np.sqrt(acc["x"] ** 2 + acc["y"] ** 2 + acc["z"] ** 2)
    acc["ep"] = epoch_index(acc["t"].to_numpy(float), starts)
    acc_ep = acc[acc["ep"] >= 0].groupby("ep")["mag"].agg(n_acc="size", motion_sd="std")

    hr = read_numeric(ds / "heart_rate" / f"{sid}_heartrate.txt", ["t", "hr"])
    hr["ep"] = epoch_index(hr["t"].to_numpy(float), starts)
    hr_ep = hr[hr["ep"] >= 0].groupby("ep")["hr"].agg(n_hr="size", hr="median")

    out = pd.DataFrame({"subject": sid, "t_start": starts, "stage": lab["stage"].astype(int)})
    out = out.join(acc_ep).join(hr_ep)
    out[["n_acc", "n_hr"]] = out[["n_acc", "n_hr"]].fillna(0).astype(int)
    out["hours"] = out["t_start"] / 3600
    out["wake"] = np.where(out["stage"] < 0, np.nan, (out["stage"] == 0).astype(float))
    return out[["subject", "t_start", "hours", "stage", "wake", "n_acc", "motion_sd", "n_hr", "hr"]]


def build(raw_dir: Path = RAW, out: Path = OUT) -> pd.DataFrame:
    ds = find_dataset_dir(raw_dir)
    ids = sorted(p.name.split("_")[0] for p in (ds / "labels").glob("*_labeled_sleep.txt"))
    frames = []
    for i, sid in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] subject {sid}", flush=True)
        frames.append(process_subject(ds, sid))
    df = pd.concat(frames, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows for {df['subject'].nunique()} subjects -> {out}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download and unzip the PhysioNet ZIP first")
    args = ap.parse_args()
    if args.download:
        download()
    build()
