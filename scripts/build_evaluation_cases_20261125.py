"""Generate real paired listening cases, plots, and pitch diagnostics."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from vqanon.audio import MelTransform, extract_pitch
from vqanon.common import ROOT, load_tensor_file, save_json
from vqanon.training import _inference_checkpoint_parts


def pitch_metrics(reference, estimated):
    n = min(len(reference), len(estimated))
    r, p = np.asarray(reference[:n]), np.asarray(estimated[:n])
    rv, pv = r > 0, p > 0
    both = rv & pv
    tp, fp, fn = int(both.sum()), int((~rv & pv).sum()), int((rv & ~pv).sum())
    corr, cents = None, None
    if both.sum() >= 3:
        a, b = np.log(r[both]), np.log(p[both])
        if a.std() > 1e-8 and b.std() > 1e-8:
            corr = float(np.corrcoef(a, b)[0, 1])
        cents = float(np.median(np.abs(1200 * np.log2(p[both] / r[both]))))
    return {"frames": n, "common_voiced_frames": tp,
            "voiced_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "log_f0_correlation_common_voiced": corr, "median_absolute_cents_common_voiced": cents}


def main():
    torch.set_num_threads(4)
    out = ROOT / "artifacts/anonymization_dev_20261125_002"
    if (out / "cases.html").exists():
        raise FileExistsError("Preserving previous case artifacts")
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    controls = json.loads((out / "controls.json").read_text(encoding="utf-8"))
    exports = json.loads((out / "exports.json").read_text(encoding="utf-8"))["items"]
    checkpoint = load_tensor_file(plan["checkpoint"], "cpu")
    config, _, _ = _inference_checkpoint_parts(checkpoint)
    audio = config["audio"]
    del checkpoint
    transform = MelTransform(audio)
    records, cache = [], {}
    # Selection labels are explicit. Best/worst are illustrative, never aggregate evidence.
    ranking = sorted(controls["items"], key=lambda r: (r["anonymous"]["wer"], r["index"]))
    selected = list(dict.fromkeys([1, 2, ranking[0]["index"], ranking[-1]["index"]]))
    for item in exports:
        i = item["index"]
        paths = {"source": out / "source_reconstruction_controls" / f"trial_{i:02d}_source.wav",
                 "reconstruction": out / "source_reconstruction_controls" / f"trial_{i:02d}_reconstruction.wav",
                 "anonymous": out / "anonymous_audio" / f"trial_{i:02d}.wav"}
        data = {}
        for key, path in paths.items():
            wave, rate = sf.read(path, dtype="float32")
            if rate != audio["sample_rate"]:
                raise ValueError("Unexpected sample rate")
            mel, energy = transform(torch.from_numpy(wave))
            pitch = extract_pitch(wave, audio, mel.shape[-1])
            data[key] = {"wave": wave, "mel": mel.numpy(), "energy": energy.numpy(), "f0": pitch,
                         "path": path.relative_to(out).as_posix()}
        r = data["source"]["f0"]
        records.append({"index": i, "speaker_id": item["speaker_id"], "random_f0_factor": item["f0_factor"],
                        "reconstruction": pitch_metrics(r, data["reconstruction"]["f0"]),
                        "anonymous_vs_requested_f0": pitch_metrics(r * item["f0_factor"], data["anonymous"]["f0"]),
                        "tracks": {k: v["f0"].tolist() for k, v in data.items()}})
        if i in selected:
            cache[i] = data
        print(f"Measured paired pitch {i}/25", flush=True)
    save_json(out / "prosody.json", {"estimator": "YAAPT low_f0_40ms_v1, same algorithm as conditions; not independent proof",
        "frame_hop_seconds": .01, "reference": "source for reconstruction; random-factor-scaled source for anonymous",
        "limitations": "F0 estimator errors, common-voiced selection bias; voiced F1 is reported separately; no emotion UAR claim",
        "items": records, "test_opened": False})
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>开发集对照试听</title>',
             '<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1100px;margin:35px auto;padding:0 20px}img{width:100%}audio{width:100%}section{margin:35px 0;border-top:1px solid #bbb}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:10px}small{color:#555}</style>',
             '<h1>开发集原声 重建 匿名对照</h1><p>固定前两条，以及匿名 WER 最低和最高的案例。全部 25 条用于汇总，案例选择不代表主观音质评级。原声播放文件经过统一单声道、16 kHz 和去直流处理。没有对合成输出降噪。</p>']
    for i in selected:
        record = controls["items"][i - 1]
        data = cache[i]
        labels = ["固定案例" if i in {1, 2} else "", "最低匿名 WER" if i == ranking[0]["index"] else "",
                  "最高匿名 WER" if i == ranking[-1]["index"] else ""]
        parts.append(f'<section><h2>案例 {i:02d} {html.escape(record["speaker_id"])} {" / ".join(x for x in labels if x)}</h2>')
        parts.append(f'<p>参考文本：{html.escape(record["transcript"])}</p>')
        parts.append('<table><tr><th>条件</th><th>试听及识别结果</th></tr>')
        for key, label in [("source", "原声"), ("reconstruction", "原说话人重建"), ("anonymous", "替换身份与随机 F0")]:
            parts.append(f'<tr><td>{label}<br>WER {record[key]["wer"]:.2%}</td><td><audio controls src="{data[key]["path"]}"></audio>{html.escape(record[key]["hypothesis"])}</td></tr>')
        parts.append('</table>')
        fig = Figure(figsize=(12, 8), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 3, sharex="col")
        for row, key in enumerate(("source", "reconstruction", "anonymous")):
            value = data[key]
            t = np.arange(len(value["wave"])) / 16000
            axes[row, 0].plot(t, value["wave"], linewidth=.4)
            axes[row, 0].set(ylim=(-1, 1), ylabel=key)
            axes[row, 1].imshow(value["mel"], origin="lower", aspect="auto", vmin=-11.51, vmax=2,
                                extent=(0, value["mel"].shape[1] * .01, 0, 80))
            f0 = value["f0"].copy()
            f0[f0 == 0] = np.nan
            axes[row, 2].plot(np.arange(len(f0)) * .01, f0, linewidth=1)
            axes[row, 2].set(ylim=(40, 520))
            if key != "source":
                requested = data["source"]["f0"].copy()
                requested[requested == 0] = np.nan
                if key == "anonymous":
                    requested *= exports[i - 1]["f0_factor"]
                axes[row, 2].plot(np.arange(len(requested)) * .01, requested, alpha=.5,
                                  linestyle="--", label="requested")
                axes[row, 2].legend()
        axes[0, 0].set_title("Waveform (same amplitude scale)")
        axes[0, 1].set_title("Log Mel (same color limits)")
        axes[0, 2].set_title("YAAPT F0 / Hz")
        for ax in axes[-1]:
            ax.set_xlabel("Time / s")
        filename = f"case_{i:02d}.png"
        fig.savefig(out / filename, dpi=130)
        fig.clear()
        parts.append(f'<img src="{filename}" alt="原声重建匿名的同尺度波形频谱音高对照"></section>')
    parts.append('</html>')
    (out / "cases.html").write_text("\n".join(parts), encoding="utf-8")
    aggregate = {}
    for condition in ("reconstruction", "anonymous_vs_requested_f0"):
        aggregate[condition] = {}
        for key in ("voiced_f1", "log_f0_correlation_common_voiced", "median_absolute_cents_common_voiced"):
            values = [r[condition][key] for r in records if r[condition][key] is not None]
            aggregate[condition][key] = {"valid_utterances": len(values),
                                        "macro_mean": float(np.mean(values)) if values else None}
    save_json(out / "prosody_summary.json", aggregate)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
