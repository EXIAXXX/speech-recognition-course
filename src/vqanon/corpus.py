"""Local corpus inventory and reproducible splits; no downloads or model loads."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from .common import save_json

CSV_FIELDS = ["path", "speaker_id", "transcript", "corpus_id", "license", "source_url",
              "speaker_verified", "sha256", "duration_seconds", "split", "split_protocol",
              "protocol_id", "inventory_id", "purpose"]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fresh_directory(path: str | Path) -> Path:
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a fresh output directory; preserving existing files: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: str | Path) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "speaker_id"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV needs path,speaker_id columns")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"Extra CSV values on line {line}; quote transcripts containing commas")
            row = {key: (value or "").strip() for key, value in row.items()}
            if not row["path"] or not row["speaker_id"]:
                raise ValueError(f"Empty path/speaker_id on CSV line {line}")
            audio = Path(row["path"])
            row["path"] = str((path.parent / audio).resolve() if not audio.is_absolute() else audio.resolve())
            rows.append(row)
    if not rows:
        raise ValueError("CSV is empty")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "speaker_verified": str(row.get("speaker_verified", False)).lower()})


def scan_librispeech(root: str | Path, corpus_id="LibriSpeech") -> list[dict]:
    """Identity inference is allowed ONLY for this explicit corpus convention."""
    root = Path(root).resolve()
    rows = []
    transcripts = sorted(root.rglob("*.trans.txt"))
    for transcript in transcripts:
        for line in transcript.read_text(encoding="utf-8-sig").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"Missing utterance/transcript in {transcript}")
            utterance, text = fields
            parts = utterance.split("-")
            if (len(parts) != 3 or not all(part.isdigit() for part in parts)
                    or transcript.parent.name != parts[1]
                    or transcript.parent.parent.name != parts[0]
                    or transcript.name != f"{parts[0]}-{parts[1]}.trans.txt"):
                raise ValueError(f"Invalid LibriSpeech speaker/chapter convention: {utterance}")
            rows.append({"path": str(transcript.parent / f"{utterance}.flac"),
                         "speaker_id": f"{corpus_id}:{parts[0]}", "transcript": text,
                         "corpus_id": corpus_id, "speaker_verified": True,
                         "license": "CC BY 4.0", "source_url": "https://www.openslr.org/12/"})
    if not rows:
        raise ValueError("No LibriSpeech *.trans.txt found; download/extract the corpus separately")
    return rows


def metadata_issues(row: dict) -> list[str]:
    issues = [f"missing_{key}" for key in ("transcript", "corpus_id", "license", "source_url")
              if not str(row.get(key, "")).strip()]
    verified = str(row.get("speaker_verified", "")).lower() == "true"
    if not verified or not row.get("speaker_id") or "unverified" in (row.get("speaker_id") or "").lower():
        issues.append("unverified_speaker")
    if row.get("purpose", "") == "engineering":
        issues.append("engineering_only")
    return issues


def inventory(rows: list[dict], output: str | Path, min_seconds=.64) -> dict:
    if not math.isfinite(min_seconds) or min_seconds <= 0:
        raise ValueError("min_seconds must be positive and finite")
    output = fresh_directory(output)
    candidates, excluded = [], []
    for index, original in enumerate(rows):
        row = dict(original)
        path = Path(row["path"]).resolve()
        row["path"] = str(path)
        try:
            info = sf.info(path)
            if info.frames <= 0 or info.duration < min_seconds:
                raise ValueError(f"too_short: need >= {min_seconds:g}s")
            if info.channels != 1:
                raise ValueError("non_mono: explicitly downmix and document before formal use")
            row.update(sha256=file_sha256(path), duration_seconds=info.duration,
                       sample_rate=info.samplerate, channels=info.channels, frames=info.frames)
            if original.get("sha256") and original["sha256"] != row["sha256"]:
                raise ValueError("content_hash_changed")
        except (OSError, RuntimeError, ValueError) as error:
            excluded.append({"path": str(path), "row": index + 1, "reason": str(error)})
            continue
        row["formal_issues"] = metadata_issues(row)
        row["speaker_verified"] = "unverified_speaker" not in row["formal_issues"]
        candidates.append(row)
    # Quarantine ALL copies if the same bytes claim different identities.
    by_hash = defaultdict(list)
    for row in candidates:
        by_hash[row["sha256"]].append(row)
    accepted = []
    for digest, copies in sorted(by_hash.items()):
        signatures = {(r["speaker_id"], " ".join(r.get("transcript", "").upper().split())) for r in copies}
        if len(signatures) > 1:
            excluded.extend({"path": r["path"], "reason": "duplicate_content_conflicting_labels",
                             "sha256": digest} for r in copies)
        else:
            # Prefer verified, documented metadata when identical copies exist.
            copies.sort(key=lambda r: (len(r["formal_issues"]), r["path"]))
            accepted.append(copies[0])
            excluded.extend({"path": r["path"], "reason": "duplicate_content", "sha256": digest}
                            for r in copies[1:])
    accepted.sort(key=lambda row: (row["speaker_id"], row["path"]))
    corpus_by_speaker = defaultdict(set)
    for row in accepted:
        corpus_by_speaker[row["speaker_id"]].add(row.get("corpus_id", ""))
    for row in accepted:
        if len(corpus_by_speaker[row["speaker_id"]]) > 1:
            row["formal_issues"].append("speaker_id_reused_across_corpora_namespace_required")
    result = {"schema": 1, "kind": "audio_inventory", "items": accepted, "excluded": excluded,
              "min_seconds": min_seconds, "validation": "audio headers and file-byte SHA256; not full decode or listening",
              "summary": {"input_rows": len(rows), "accepted": len(accepted), "excluded": len(excluded),
                          "speakers": len({row["speaker_id"] for row in accepted}),
                          "hours": sum(row["duration_seconds"] for row in accepted) / 3600,
                          "formal_issue_counts": dict(Counter(issue for row in accepted for issue in row["formal_issues"])),
                          "metadata_eligible": bool(accepted) and all(not r["formal_issues"] for r in accepted)},
              "limitations": ["Speaker verification means corpus-label provenance, not biometric proof.",
                              "Byte hashes do not catch re-encoded/resampled copies of the same speech.",
                              "Inventory eligibility is not full experimental or grading acceptance."]}
    result["inventory_id"] = fingerprint(accepted)
    save_json(output / "inventory.json", result)
    save_json(output / "audit.json", {key: value for key, value in result.items() if key != "items"})
    write_csv(output / "accepted.csv", accepted)
    return {"inventory": str(output / "inventory.json"), **result["summary"]}


def make_splits(inventory_path: str | Path, output: str | Path, seed=42,
                protocol="speaker-disjoint", dev_fraction=.1, test_fraction=.1,
                engineering=False) -> dict:
    if (not all(math.isfinite(f) and 0 < f < 1 for f in (dev_fraction, test_fraction))
            or dev_fraction + test_fraction >= 1):
        raise ValueError("dev/test fractions must be positive and sum to <1")
    if protocol not in ("speaker-disjoint", "utterance-disjoint"):
        raise ValueError("Unknown split protocol")
    source = Path(inventory_path).resolve()
    data = json.loads(source.read_text(encoding="utf-8"))
    items = data.get("items", [])
    if data.get("kind") != "audio_inventory" or not items:
        raise ValueError("Need a nonempty audio_inventory")
    if fingerprint(items) != data.get("inventory_id"):
        raise ValueError("Inventory fingerprint mismatch; re-index rather than edit audited data")
    if not engineering and any(row["formal_issues"] for row in items):
        raise ValueError("Formal split blocked by missing provenance/unverified labels; see audit.json. "
                         "--engineering permits ONLY explicitly diagnostic data")
    hashes = [row["sha256"] for row in items]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate content in inventory")
    groups = defaultdict(list)
    for row in items:
        key = row["speaker_id"] if protocol == "speaker-disjoint" else row["sha256"]
        groups[key].append(row)
    # Stable hash ordering is independent of input order / Python random versions.
    keys = sorted(groups, key=lambda key: (fingerprint([seed, key]), key))
    if len(keys) < 3:
        raise ValueError(f"Need >=3 {'speakers' if protocol == 'speaker-disjoint' else 'utterances'} for nonempty splits")
    n_dev, n_test = max(1, int(len(keys) * dev_fraction)), max(1, int(len(keys) * test_fraction))
    partitions = {"dev": keys[:n_dev], "test": keys[n_dev:n_dev + n_test], "train": keys[n_dev + n_test:]}
    if not partitions["train"]:
        raise ValueError("Fractions leave no training data")
    settings = {"seed": seed, "protocol": protocol, "dev_fraction": dev_fraction,
                "test_fraction": test_fraction, "inventory_id": data["inventory_id"],
                "purpose": "engineering" if engineering else "research"}
    protocol_id = fingerprint(settings)
    splits = {}
    for role, selected in partitions.items():
        splits[role] = [dict(row, split=role, split_protocol=protocol, protocol_id=protocol_id,
                             inventory_id=data["inventory_id"], purpose=settings["purpose"])
                        for key in selected for row in sorted(groups[key], key=lambda r: r["path"])]
    speaker_sets = {role: {r["speaker_id"] for r in rows} for role, rows in splits.items()}
    text_sets = {role: {" ".join(r.get("transcript", "").upper().split()) for r in rows}
                 - {""} for role, rows in splits.items()}
    pairs = [("train", "dev"), ("train", "test"), ("dev", "test")]
    overlaps = {f"{a}/{b}": len(speaker_sets[a] & speaker_sets[b]) for a, b in pairs}
    pool_speakers = speaker_sets["train"]
    # Pool is derived ONLY from training, never dev/test. Known-speaker evaluation
    # must subtract its own source identity; unseen-speaker evaluation need not.
    worst_non_source = min(len(pool_speakers - {r["speaker_id"]}) for role in ("dev", "test") for r in splits[role])
    pool_ready = not engineering and worst_non_source >= 200
    blockers = []
    if engineering:
        blockers.append("engineering_only_not_formal_experiment")
    if not pool_ready:
        blockers.append(f"pool_requires_200_non_source_speakers_current_min_{worst_non_source}")
    result = {"schema": 1, "kind": "split_protocol", **settings, "protocol_id": protocol_id,
              "counts": {role: {"utterances": len(rows), "speakers": len(speaker_sets[role]),
                                "hours": sum(r["duration_seconds"] for r in rows) / 3600}
                         for role, rows in splits.items()},
              "speaker_overlap": overlaps, "content_hash_overlap": 0,
              "normalized_transcript_overlap": {f"{a}/{b}": len(text_sets[a] & text_sets[b]) for a, b in pairs},
              "pool": {"source": "train_only", "speakers": len(pool_speakers),
                       "min_non_source_eval_speakers": worst_non_source, "paper_count_ready": pool_ready},
              "blockers": blockers,
              "scope": "Local reproducible protocol, NOT a claim to match the paper/VoicePrivacy official trial lists.",
              "evaluation_pending": ["ASR WER", "speaker verification enrollment/trials and EER",
                                     "UAR task/dataset definition", "F0 and identity control", "listening"]}
    output = fresh_directory(output)
    for role, rows in splits.items():
        write_csv(output / f"{role}.csv", rows)
    write_csv(output / "pool.csv", splits["train"])
    result["csv_sha256"] = {role: file_sha256(output / f"{role}.csv") for role in (*splits, "pool")}
    save_json(output / "protocol.json", result)
    return {"protocol": str(output / "protocol.json"), **result}
