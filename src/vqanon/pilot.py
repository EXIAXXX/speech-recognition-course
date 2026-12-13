"""Audited, speaker-balanced local pilot selection. Never selects final test data."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .common import save_json
from .corpus import file_sha256, fingerprint, fresh_directory, read_csv, write_csv


def balanced_selection(rows, per_speaker, seed=42, min_seconds=4, max_seconds=12):
    if per_speaker < 1 or min_seconds <= 0 or max_seconds < min_seconds:
        raise ValueError("Invalid selection settings")
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker_id"]].append(row)
    selected = {}
    for name, candidates in groups.items():
        eligible = [r for r in candidates if min_seconds <= float(r["duration_seconds"]) <= max_seconds]
        eligible.sort(key=lambda r: (fingerprint([seed, r["sha256"]]), r["path"]))
        if len(eligible) < per_speaker:
            raise ValueError(f"Insufficient duration-eligible recordings for {name}; do not silently drop a speaker")
        selected[name] = eligible[:per_speaker]
    names = sorted(selected, key=lambda name: (fingerprint([seed, name]), name))
    # Round robin, so early feature benchmarks/codebook initialization cover people.
    return [selected[name][index] for index in range(per_speaker) for name in names]


def expand_training_selection(rows, previous, per_speaker=20, seed=42, max_seconds=16):
    """Keep every previous train clip, then add deterministic train-only rows."""
    if not previous or any(r.get('split')!='train' for r in [*rows,*previous]):
        raise ValueError('Expansion accepts training rows only')
    by_hash={r['sha256']:r for r in rows}
    if len(by_hash)!=len(rows) or len({r['sha256'] for r in previous})!=len(previous):
        raise ValueError('Duplicate audio in training selection')
    counts=defaultdict(int)
    for row in previous:
        parent=by_hash.get(row['sha256'])
        if parent is None or any(parent[k]!=row[k] for k in ['path','speaker_id','transcript']):
            raise ValueError('Previous clip is not in the frozen parent train split')
        counts[row['speaker_id']]+=1
    if set(counts)!={r['speaker_id'] for r in rows} or len(set(counts.values()))!=1:
        raise ValueError('Preserve the same equally represented training speakers')
    added=per_speaker-next(iter(counts.values()))
    if added<=0:
        raise ValueError('Expansion must add clips per speaker')
    old_hashes={r['sha256'] for r in previous}
    remaining=[r for r in rows if r['sha256'] not in old_hashes]
    return list(previous)+balanced_selection(remaining,added,seed,min_seconds=4,max_seconds=max_seconds)


def create_pilot(parent: Path, output: Path, per_speaker=4, seed=42, min_seconds=4, max_seconds=12):
    parent = parent.resolve()
    protocol_path = parent / "protocol.json"
    audit = json.loads(protocol_path.read_text(encoding="utf-8"))
    selected = {}
    for role, count in (("train", per_speaker), ("dev", 1)):
        source = parent / f"{role}.csv"
        if file_sha256(source) != audit["csv_sha256"][role]:
            raise ValueError(f"Parent {role} CSV hash mismatch")
        rows = read_csv(source)
        if any(row.get("split") != role or row.get("protocol_id") != audit["protocol_id"] for row in rows):
            raise ValueError("Parent split metadata mismatch")
        selected[role] = balanced_selection(rows, count, seed, min_seconds, max_seconds)
    train_ids = {r["speaker_id"] for r in selected["train"]}
    dev_ids = {r["speaker_id"] for r in selected["dev"]}
    if train_ids & dev_ids:
        raise ValueError("Train/dev identities overlap")
    settings = {"kind": "speaker_balanced_pilot", "parent_protocol_id": audit["protocol_id"],
                "parent_protocol_sha256": file_sha256(protocol_path), "seed": seed,
                "train_per_speaker": per_speaker, "dev_per_speaker": 1,
                "min_seconds": min_seconds, "max_seconds": max_seconds,
                "selected_sha256": {role: [r["sha256"] for r in rows] for role, rows in selected.items()}}
    protocol_id = fingerprint(settings)
    output = fresh_directory(output)
    for role, rows in selected.items():
        for row in rows:
            row["protocol_id"] = protocol_id
        write_csv(output / f"{role}.csv", rows)
    result = {"schema": 1, "kind": "split_protocol", "protocol_id": protocol_id,
              "parent_protocol": str(protocol_path), "selection": settings,
              "counts": {role: {"speakers": len({r["speaker_id"] for r in rows}), "utterances": len(rows),
                                "hours": sum(float(r["duration_seconds"]) for r in rows) / 3600}
                         for role, rows in selected.items()},
              "csv_sha256": {role: file_sha256(output / f"{role}.csv") for role in selected},
              "speaker_overlap": 0, "test_accessed": False,
              "claim": "Bounded local pilot, not all training hours or the official VoicePrivacy evaluation protocol"}
    save_json(output / "protocol.json", result)
    return result
