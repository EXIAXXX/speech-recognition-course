"""Local pilot dashboard, with PID creation-time checks (no process signals)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from .download_monitor import ROOT, make_handler, read_json

DEFAULT_JOB = ROOT / "artifacts/multispeaker_pilot_20261026_001"
LABELS = {"benchmark_reconstruction": "短程重建检查", "benchmark_gan": "短程GAN检查",
          "prepare_train": "提取训练特征", "prepare_dev": "提取开发特征", "build_pool": "构建真实说话人池",
          "reconstruction": "重建预训练", "gan": "GAN训练", "evaluation_export": "导出开发集试听与条件对照",
          "pilot_complete": "本轮训练已完成", "failed": "任务失败",
          "diagnosis": "完整句辨词与声码器诊断", "diagnosis_complete": "诊断已完成",
          "quality_rejected": "试听未通过", "waiting_gpu": "等待显卡空闲后训练",
          "reconstruction_complete": "重建训练阶段完成", "stability_rejected": "码本稳定性未通过",
          "probe_preparation": "准备音质诊断数据", "probe_training": "训练音质诊断模型",
          "foundation_audit": "核查论文、数据与实际训练覆盖"}
LABELS['listening_review']='本轮检查完成，等待试听'


def process_identity(pid):
    if os.name != "nt":
        try:
            return {"pid": pid, "birth": Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]}
        except (OSError, IndexError):
            return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
            return None
        born, ended, system, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(born), ctypes.byref(ended), ctypes.byref(system), ctypes.byref(user)):
            return None
        return {"pid": pid, "birth": str((born.dwHighDateTime << 32) | born.dwLowDateTime)}
    finally:
        kernel.CloseHandle(handle)


def tail_metrics(path, limit=240):
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 300000))
            lines = handle.read().splitlines()
        result = []
        for line in lines[-limit:]:
            try:
                row = json.loads(line)
                if all(key in row for key in ("step", "mel_l1", "vq")):
                    result.append({key: row[key] for key in ("step", "mel_l1", "vq", "seconds")})
            except (ValueError, KeyError):
                pass
        return result
    except OSError:
        return []


class TrainingMonitor:
    service = "vqanon-training-monitor"

    def __init__(self, job):
        self.job = job.resolve()

    def snapshot(self):
        status = read_json(self.job / "status.json") or {}
        plan = read_json(self.job / "plan.json") or {}
        identity = read_json(self.job / "worker.json")
        running = process_identity(identity["pid"]) == identity if identity else None
        phase = status.get("phase", "unknown")
        progress_file = status.get("progress_file")
        allowed_progress = progress_file and Path(progress_file).resolve().is_relative_to(self.job)
        progress = read_json(Path(progress_file)) if allowed_progress else {}
        progress = progress or {}
        # Restrict paths to this job even though this is local metadata.
        if phase == 'listening_review':
            state,title='warning','本轮训练和检查完成：音质尚未验收'
        elif phase == "stability_rejected":
            state, title = "warning", "码本稳定性未通过，训练已停止并保留检查点"
        elif phase == "reconstruction_complete":
            state, title = "warning", ("重建训练已完成：等待试听验收" if status.get("engineering_word_gate_passed")
                                       else "重建训练已完成：清晰度尚未通过")
        elif phase in ("diagnosis_complete", "quality_rejected"):
            state, title = "warning", "诊断已完成：主模型音质仍未通过" if phase == "diagnosis_complete" else "试听未通过：清晰度与嗡声仍需改进"
        elif phase == "pilot_complete":
            state, title = "complete", "本轮训练已完成，等待试听与评估"
        elif phase == "failed":
            state, title = "failed", "任务已停止，请查看错误"
        elif running is False:
            state, title = "interrupted", "后台任务未运行，进度不会继续增加"
        elif running is None:
            state, title = "warning", "无法确认后台进程"
        else:
            state, title = "downloading", LABELS.get(phase, "正在运行")
        if phase == "waiting_gpu" and running:
            state, title = "warning", "后台已就绪，等待显卡空闲后自动训练"
        if phase == "reconstruction" and status.get("experiment", "").startswith("stability_") and running:
            title = "验证码本稳定性"
        update = progress.get("time_utc", status.get("time_utc"))
        if allowed_progress and progress and not progress.get('time_utc'):
            # Older probes omit timestamps while updating the JSON normally.
            # Use its actual write time instead of the phase's start time.
            try:
                update = datetime.fromtimestamp(Path(progress_file).stat().st_mtime, timezone.utc).isoformat()
            except OSError:
                pass
        try:
            age = max(0, time.time() - datetime.fromisoformat(update.replace("Z", "+00:00")).timestamp())
        except (ValueError, TypeError, AttributeError):
            age = None
        if running and phase not in ("failed", "pilot_complete", "diagnosis_complete", "quality_rejected", "reconstruction_complete", "stability_rejected") and age is not None and age > 90:
            state, title = "warning", "进程仍在，但状态较久未更新，请留意"
        stage_done = progress.get("completed", progress.get("step", 0) - progress.get("initial_step", 0))
        stage_total = progress.get("total", progress.get("steps_this_run", 0))
        elapsed = progress.get("elapsed_seconds", 0)
        downloading_asr = phase == "diagnosis" and progress.get("stage") == "download_asr"
        if downloading_asr:
            stage_done = round(progress.get("downloaded_bytes", 0) / 2 ** 20, 1)
            stage_total = round(progress.get("download_total_bytes", 0) / 2 ** 20, 1)
            if running and state == "downloading":
                title = "下载语音识别评估模型，主模型未训练"
        eta = elapsed / stage_done * (stage_total - stage_done) if stage_done > 0 and running else None
        if running and 'run_initial_step' in progress:
            # Total progress includes earlier runs; throughput must use only
            # updates completed by this resumed process.
            run_done=stage_done-progress['run_initial_step']
            seconds_per_step=progress.get('metrics',{}).get('seconds')
            if run_done>0 and isinstance(seconds_per_step,(int,float)) and seconds_per_step>0:
                eta=seconds_per_step*max(0,stage_total-stage_done)
            else:
                eta=elapsed/run_done*max(0,stage_total-stage_done) if run_done>0 else None
        if phase == 'prepare_train' and 'estimated_remaining_seconds' in progress:
            # Resumed files count toward completion, but were not extracted
            # during this process. Use measured new-file throughput instead.
            estimate = progress['estimated_remaining_seconds']
            eta = estimate if running and isinstance(estimate, (int, float)) and estimate >= 0 else None
        if phase == "waiting_gpu":
            eta = max(0, 30 - stage_done) if stage_done > 0 else None
        training = phase in ("reconstruction", "gan", "benchmark_reconstruction", "benchmark_gan", "stability_rejected", "probe_training")
        stage_directory = Path(progress_file).parent if allowed_progress else self.job / phase
        experiment_path=Path(status.get('experiment_directory',str(stage_directory))).resolve()
        active_plan=(read_json(experiment_path/'plan.json') or {}) if experiment_path.is_relative_to(self.job) else {}
        active_counts=active_plan.get('counts',plan.get('counts'))
        metrics = tail_metrics(stage_directory / "metrics.jsonl") if training else []
        checkpoint = read_json(stage_directory / "checkpoint_status.json") if training else None
        intelligibility = None
        evaluation_file = status.get("intelligibility_report") or status.get("evaluation")
        if evaluation_file and Path(evaluation_file).resolve().is_relative_to(self.job):
            evaluation = read_json(Path(evaluation_file)) or {}
            dev = evaluation.get("summary", {}).get("dev", {})
            reconstruction = dev.get("reconstruction", {})
            if isinstance(reconstruction.get("wer"), (int, float)):
                intelligibility = {"wer": reconstruction["wer"], "reference_wer": dev.get("reference", {}).get("wer"),
                    "variant_label": evaluation.get("diagnostic_branch_label"),
                    "errors": reconstruction.get("errors"), "reference_words": reconstruction.get("reference_words"),
                    "utterances": reconstruction.get("utterances"), "checkpoint_step": evaluation.get("step"),
                    "engineering_threshold": .30, "official_benchmark": False, "listening_accepted": False}
            # Joint-wave cross-check uses independent Whisper and a flat
            # summary, rather than the old CTC dev/variant nesting.
            summary=evaluation.get('summary',{})
            # Main architecture uses a fixed additional32-record dev panel,
            # with a400-update parent. Keep that cohort/baseline explicit.
            fresh=summary.get('fresh_dev',{})
            current=fresh.get('current2200',{})
            if intelligibility is None and isinstance(current.get('wer'),(int,float)):
                intelligibility=dict(wer=current['wer'],reference_wer=fresh.get('reference',{}).get('wer'),
                    variant_label='Whisper固定32条开发录音',errors=current.get('errors'),
                    reference_words=current.get('reference_words'),utterances=current.get('utterances'),
                    checkpoint_step=active_plan.get('total_model_updates',2200),official_benchmark=False,
                    listening_accepted=False,previous_wer=fresh.get('parent400',{}).get('wer'),
                    previous_label='400步主结构起点',screening_passed=not evaluation.get('failures'),diagnostic_only=True)
            if intelligibility is None and current.get('unscored_utterances',0)>0:
                intelligibility=dict(wer=None,recognition_incomplete=True,
                    unscored_utterances=current['unscored_utterances'],utterances=current.get('utterances'),
                    variant_label='Whisper固定32条开发录音',checkpoint_step=active_plan.get('total_model_updates',2200),
                    official_benchmark=False,listening_accepted=False,screening_passed=False,diagnostic_only=True)
            if intelligibility is None and isinstance(summary.get('wer'),(int,float)) and 'quality' in evaluation:
                intelligibility=dict(wer=summary['wer'],reference_wer=None,
                    variant_label='Whisper独立辨词诊断',errors=summary.get('errors'),
                    reference_words=summary.get('reference_words'),utterances=len(evaluation.get('items',[])),
                    checkpoint_step=active_plan.get('steps'),official_benchmark=False,listening_accepted=False,
                    previous_wer=summary.get('previous22',{}).get('wer'),
                    screening_passed=not evaluation.get('failures') and not evaluation.get('train_only_gate_failed'),
                    diagnostic_only=evaluation.get('diagnostic_only',False))
        if phase in ("pilot_complete", "reconstruction_complete", "diagnosis_complete", "listening_review") and status.get("checkpoint"):
            final_checkpoint = Path(status["checkpoint"]).resolve()
            if final_checkpoint.is_relative_to(self.job):
                checkpoint = read_json(final_checkpoint.parent / "checkpoint_status.json")
                metrics = tail_metrics(final_checkpoint.parent / "metrics.jsonl")
            if phase != "diagnosis_complete" and status.get("final_step"):
                stage_done = stage_total = status["final_step"]
        comparison = None
        comparison_pointer = read_json(self.job / 'quality_comparison_latest.json') or {}
        comparison_path = comparison_pointer.get('report')
        if comparison_path and Path(comparison_path).resolve().is_relative_to(self.job):
            comparison_report = read_json(Path(comparison_path)) or {}
            if comparison_report.get('complete') and isinstance(comparison_report.get('reports'), dict):
                comparison = dict(label=comparison_pointer.get('label', '最近完成的对照实验'),
                    decision=comparison_report.get('decision'), branches=[dict(name=name,
                        train_wer=value.get('panels',{}).get('train_probe',{}).get('wer'),
                        train_count=value.get('panels',{}).get('train_probe',{}).get('utterances'),
                        old_dev_wer=value.get('panels',{}).get('old_dev_regression',{}).get('wer'),
                        old_dev_count=value.get('panels',{}).get('old_dev_regression',{}).get('utterances'),
                        fresh_dev_wer=value.get('panels',{}).get('fresh_dev',{}).get('wer'),
                        fresh_dev_count=value.get('panels',{}).get('fresh_dev',{}).get('utterances'),
                        failures=value.get('failures',[])) for name,value in comparison_report['reports'].items()],
                    quality_accepted=False)
        return {"service": self.service, "job": str(self.job), "state": state, "title": title,
                "phase": phase, "phase_label": LABELS.get(phase, phase), "worker_running": running,
                "stage_done": stage_done, "stage_total": stage_total, "stage_unit": "秒空闲" if phase == "waiting_gpu" else "MiB" if downloading_asr else "步" if training or phase in ("pilot_complete", "reconstruction_complete") or str(progress.get('stage','')).endswith('quality_unaccepted') else "条",
                "stage_percent": round(100 * stage_done / stage_total, 2) if stage_total else None,
                "eta_seconds": eta, "status_age_seconds": age, "task_updated_utc": update,
                "progress": progress, "metrics": metrics, "checkpoint": checkpoint, "plan_counts": active_counts,
                "experiment_label":active_plan.get('experiment_label'),
                "checkpoint_every":active_plan.get('checkpoint_every'),
                "error": status.get("error"), "reason": status.get("reason"), "failed_phase": status.get("failed_phase"),
                "intelligibility": intelligibility, "diagnostic_comparison": comparison, "note": status.get("note"),
                "server_time_utc": datetime.now(timezone.utc).isoformat(),
                "claim": "本轮是201人开发实验，不是论文全量训练；损失下降不等于音质或匿名化验收通过。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    if args.open:
        try:
            with urllib.request.urlopen(url + "health", timeout=2) as response:
                health = json.load(response)
        except (OSError, ValueError, urllib.error.URLError):
            health = None
        if health:
            if health.get("service") != "vqanon-training-monitor" or health.get("job") != str(args.job.resolve()):
                parser.error("Port is occupied by a different service/job")
            webbrowser.open(url)
            return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(TrainingMonitor(args.job), page="training"))
    if sys.stdout is not None:
        print(f"Training dashboard: {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
