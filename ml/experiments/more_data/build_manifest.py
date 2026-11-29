"""Build the combined clip manifest for the more-data experiments, and fix the new hold-out speakers.

Corpora:
  RAVDESS   actors 01-24 (actors 21-24 are the old test set, reported only as secondary)
  CREMA-D   91 actors (ids 1001-1091), filename <actor>_<sentence>_<EMO>_<level>.wav

Hold-out (new test set, chosen before any training, seeded):
  14 of the 91 CREMA-D actors (about 15% of the clips). ESD is not used.
  Hold-out speakers are written to ml/metadata/more_data/holdout.json. Nothing in this script looks at audio.

Labels:
  6-class: neutral(+calm), happy, sad, angry, fearful, disgust.
  5-class: neutral(+calm), happy, sad, angry, surprised (surprised from RAVDESS only).
  4-class: neutral(+calm), happy, sad, angry.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
METADATA = ROOT / "ml" / "metadata" / "more_data"
EXTERNAL = ROOT / "ml" / "data" / "external"
CREMA_DIR = EXTERNAL / "crema-d-repo" / "AudioWAV"
SEED = 20260502
CREMA_HOLDOUT_COUNT = 14

CREMA_EMOTION = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
RAVDESS_EMOTION = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
LABEL_5 = {"neutral": "neutral", "calm": "neutral", "happy": "happy", "sad": "sad", "angry": "angry", "surprised": "surprised"}
LABEL_6 = dict(LABEL_5, fearful="fearful", disgust="disgust")
CREMA_NAME = re.compile(r"^(\d{4})_([A-Z]+)_([A-Z]{3})_([A-Z]{2})\.wav$")


def crema_rows() -> list[dict[str, str]]:
    rows = []
    for path in sorted(CREMA_DIR.glob("*.wav")):
        match = CREMA_NAME.match(path.name)
        if not match:
            raise SystemExit(f"unexpected CREMA-D file name: {path.name}")
        actor, sentence, emotion_code, level = match.groups()
        emotion = CREMA_EMOTION[emotion_code]
        rows.append({"corpus": "cremad", "speaker": actor, "file": path.name, "emotion": emotion, "sentence": sentence, "level": level})
    return rows


def ravdess_rows() -> list[dict[str, str]]:
    import csv as _csv

    manifest = ROOT / "ml" / "metadata" / "ravdess_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in _csv.DictReader(handle):
            rows.append({"corpus": "ravdess", "speaker": row["actor_id"], "file": row["relative_path"].replace("\\", "/"), "emotion": row["emotion"], "sentence": row["statement_id"], "level": row["intensity"]})
    return rows


def choose_holdout(speakers: list[str]) -> list[str]:
    rng = random.Random(SEED)
    return sorted(rng.sample(sorted(speakers), CREMA_HOLDOUT_COUNT))


def main() -> None:
    METADATA.mkdir(parents=True, exist_ok=True)
    crema = crema_rows()
    crema_speakers = sorted({r["speaker"] for r in crema})
    if len(crema_speakers) != 91:
        print(f"warning: expected 91 CREMA-D actors, found {len(crema_speakers)}", file=sys.stderr)
    holdout_path = METADATA / "holdout.json"
    if holdout_path.exists():
        holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
        crema_holdout = holdout["cremad_speakers"]
    else:
        crema_holdout = choose_holdout(crema_speakers)
        holdout_path.write_text(json.dumps({
            "chosen_before_training": True,
            "seed": SEED,
            "cremad_speakers": crema_holdout,
            "esd_speakers": [],
        }, indent=2) + "\n", encoding="utf-8")

    ravdess = ravdess_rows()
    rows = []
    for row in ravdess + crema:
        speaker = row["speaker"]
        if row["corpus"] == "ravdess":
            split = "test_old_21_24" if int(speaker) >= 21 else "dev"
        else:
            split = "holdout" if speaker in crema_holdout else "dev"
        row["split"] = split
        row["label_5"] = LABEL_5.get(row["emotion"], "")
        row["label_6"] = LABEL_6.get(row["emotion"], "")
        rows.append(row)

    out = METADATA / "clips.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row['corpus']}/{row['split']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"clips": len(rows), "counts": counts, "cremad_holdout_speakers": crema_holdout}, indent=2))


if __name__ == "__main__":
    main()
