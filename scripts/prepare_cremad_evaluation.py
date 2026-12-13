"""Create a deterministic actor-balanced panel from the audio-only crowd ratings."""
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ser/cremad"
REV = "1658cd342dff90010aa843eaeebd53610a08b1dc"
REPO = "CheyneyComputerScience/CREMA-D"
RAW = f"https://raw.githubusercontent.com/{REPO}/{REV}"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}/{REV}"
LABELS = {"N": "neu", "H": "hap", "A": "ang", "S": "sad"}


def fetch(url, dest):
    temp = dest.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors", "--connect-timeout", "8", "--max-time", "90", url, "-o", str(temp)], check=True)
    temp.replace(dest)


def get_audio(item):
    name = item["utterance_id"] + ".wav"
    target = DATA / name
    meta = target.with_suffix(".oid")
    if not meta.exists():
        pointer_url = f"https://cdn.jsdelivr.net/gh/{REPO}@{REV}/AudioWAV/{name}"
        pointer = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--retry-all-errors",
                                          "--max-time", "25", pointer_url], text=True)
        meta.write_text(pointer)
    digest = next(line.split(":")[1] for line in meta.read_text().splitlines() if line.startswith("oid sha256:"))
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        urls = [f"{MEDIA}/AudioWAV/{name}",
                f"https://ghfast.top/https://github.com/{REPO}/raw/{REV}/AudioWAV/{name}",
                f"https://gh-proxy.com/{MEDIA}/AudioWAV/{name}"]
        with tempfile.TemporaryDirectory(dir=DATA) as folder:
            local = Path(folder) / name
            for url in urls * 2:
                run = subprocess.run(["curl", "-fsSL", "--max-time", "18", url, "-o", str(local)],
                                     capture_output=True)
                if run.returncode == 0 and hashlib.sha256(local.read_bytes()).hexdigest() == digest:
                    local.replace(target)
                    break
            else:
                raise OSError(f"Could not retrieve verified audio for {name}")
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Audio checksum mismatch {name}")
    return {**item, "sha256": digest}


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    votes = DATA / "summaryTable.csv"
    if not votes.exists():
        fetch(f"{RAW}/processedResults/summaryTable.csv", votes)
    groups = defaultdict(lambda: defaultdict(list))
    with votes.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["VoiceVote"] in LABELS:
                name = row["FileName"]
                groups[name.split("_")[0]][LABELS[row["VoiceVote"]]].append(name)
    score = lambda name: hashlib.sha256(("A086-20261213/" + name).encode()).hexdigest()
    actors = sorted((actor for actor in groups if len(groups[actor]) == 4), key=score)[:12]
    panel = [{"actor": a, "emotion": label, "utterance_id": min(groups[a][label], key=score)}
             for a in actors for label in LABELS.values()]
    if len(panel) != 48:
        raise ValueError("Expected twelve actors and four audio-voted emotions")
    with ThreadPoolExecutor(max_workers=6) as executor:
        items = list(executor.map(get_audio, panel))
    (DATA / "panel.json").write_text(json.dumps({"revision": REV, "items": items}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

