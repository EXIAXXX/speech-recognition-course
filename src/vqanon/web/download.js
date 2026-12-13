"use strict";
const byId = id => document.getElementById(id);
const clock = value => value ? new Intl.DateTimeFormat("zh-CN", {timeZone:"Asia/Shanghai", month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"}).format(new Date(value)) : "—";
const duration = seconds => {
  if (seconds == null || !Number.isFinite(seconds)) return "计算中";
  if (seconds < 60) return "不足 1 分钟";
  const minutes = Math.ceil(seconds / 60);
  return minutes >= 60 ? `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分` : `${minutes} 分钟`;
};
let lastSuccess = null;
function render(data) {
  document.title = `${data.state === "failed" || data.state === "interrupted" ? "⚠ " : ""}${data.title} ${data.percent.toFixed(1)}% · 语料监控`;
  byId("dataset").textContent = data.dataset;
  byId("state").className = `state ${data.state}`;
  byId("state-title").textContent = data.title;
  byId("state-message").textContent = data.message;
  byId("percent").textContent = data.percent.toFixed(2);
  byId("progress-fill").style.width = `${Math.max(0, Math.min(100, data.percent))}%`;
  byId("progress").setAttribute("aria-valuenow", data.percent);
  byId("bytes").textContent = `${(data.downloaded_bytes / 1e9).toFixed(2)} GB / ${(data.total_bytes / 1e9).toFixed(2)} GB`;
  byId("speed").textContent = data.recent_bytes_per_second == null ? "采样中" : `${(data.recent_bytes_per_second / 1048576).toFixed(2)} MiB/s`;
  byId("eta").textContent = data.percent >= 100 ? "下载已完成" : (data.worker_running === false ? "已停止" : duration(data.eta_seconds));
  byId("worker").textContent = data.worker_running === true ? "运行中" : data.worker_running === false ? "已退出" : "无法确认";
  byId("heartbeat").textContent = `任务状态：${data.status_age_seconds == null ? "未知" : Math.round(data.status_age_seconds) + " 秒前更新"}`;
  byId("task-time").textContent = `任务更新时间 ${clock(data.task_updated_utc)}`;
  byId("file-time").textContent = clock(data.last_file_write_utc);
  byId("job-path").textContent = data.job;
  byId("phase-label").textContent = data.phase_label;
  byId("error-panel").hidden = !data.error;
  byId("error-message").textContent = data.error_type ? `${data.error_type}: ${data.error}` : data.error;
  const ids = ["download", "verify", "extract", "index", "ready"];
  const stage = data.phase === "data_ready" ? 4 : data.protocol_exists ? 3 : data.phase === "creating_splits" || data.phase === "indexing" ? 3 : data.phase === "extracting" ? 2 : data.phase.includes("verifying") || data.phase === "merging_ranges" ? 1 : 0;
  ids.forEach((id, index) => {
    const done = index === 0 ? data.percent >= 100 : index === 1 ? data.verified : index === 2 ? data.extracted : index === 3 ? data.protocol_exists : data.state === "complete";
    byId(`step-${id}`).className = done ? "done" : index === stage && data.worker_running ? "current" : "";
  });
  byId("connection").className = "connection";
  byId("connection").textContent = "● 已连接 · 自动刷新";
  byId("poll-time").textContent = `面板刷新 ${clock(data.server_time_utc)}`;
}
async function poll() {
  try {
    const response = await fetch("/api/status", {cache:"no-store", signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (data.service !== "vqanon-download-monitor") throw new Error("服务不匹配");
    render(data);
    lastSuccess = new Date().toISOString();
  } catch (_) {
    document.title = "⚠ 连接断开 · 语料监控";
    byId("connection").className = "connection lost";
    byId("connection").textContent = "● 面板连接已断开";
    byId("state").className = "state warning";
    byId("state-title").textContent = "无法取得实时状态";
    byId("state-message").textContent = `以下数字已过期，不能据此确认下载还在进行。最后一次成功刷新：${clock(lastSuccess)}。可重新双击“查看下载进度.cmd”打开服务。`;
    byId("speed").textContent = "未知";
    byId("eta").textContent = "未知";
    byId("worker").textContent = "未知";
    byId("heartbeat").textContent = "页面连接断开，不等于下载进程已退出";
  } finally {
    setTimeout(poll, 2000);
  }
}
poll();
