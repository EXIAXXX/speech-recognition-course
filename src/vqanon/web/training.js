"use strict";
const el = id => document.getElementById(id);
function plot(rows) {
  const canvas = el("curve"), c = canvas.getContext("2d");
  canvas.style.width = "100%";
  canvas.style.height = "200px";
  c.clearRect(0,0,960,200);
  if (!rows.length) { c.fillStyle="#677986";c.font="16px sans-serif";c.fillText("等待当前阶段训练数据…",20,100);return; }
  const values=rows.map(r=>r.mel_l1??r.mel), high=Math.max(...values), low=Math.min(...values);
  c.strokeStyle="#dce5e7";c.strokeRect(52,15,888,155);
  c.fillStyle="#677986";c.font="12px sans-serif";c.fillText(high.toFixed(3),1,25);c.fillText(low.toFixed(3),1,170);
  c.fillText(`step ${rows[0].step}`,52,192);c.fillText(`step ${rows.at(-1).step}`,850,192);
  c.beginPath();c.strokeStyle="#007f75";c.lineWidth=2;
  values.forEach((v,i)=>{const x=52+i/Math.max(1,values.length-1)*888,y=170-(v-low)/Math.max(.001,high-low)*155;i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();
}
async function poll(){
  try{
    const response=await fetch("/api/status",{cache:"no-store",signal:AbortSignal.timeout(5000)});
    if(!response.ok)throw Error("API unavailable");
    const d=await response.json();if(d.service!=="vqanon-training-monitor")throw Error("wrong service");
    const train=d.plan_counts?.train;
    if(el("dataset-summary")&&train)el("dataset-summary").textContent=`${train.speakers}人 · ${train.utterances}条训练录音${typeof train.hours==="number"?` · ${train.hours.toFixed(2)}小时`:""} · 未使用最终测试集`;
    if(el("experiment-label"))el("experiment-label").textContent=d.experiment_label||"多说话人开发实验";
    if(el("save-note"))el("save-note").textContent=d.checkpoint_every?`本轮每${d.checkpoint_every}步保存；关机后需要恢复`:"按本轮计划保存；关机后需要恢复";
    el("state").className=`state ${d.state}`;el("title").textContent=d.title;
    document.title=`${d.state==="failed"||d.state==="interrupted"?"⚠ ":""}${d.phase_label} · 训练进度`;
    el("connection").textContent="● 已连接 · 自动刷新";el("connection").className="connection";
    el("percent").textContent=d.stage_percent==null?"—":d.stage_percent.toFixed(1);
    el("progress-fill").style.width=`${Math.min(100,d.stage_percent||0)}%`;
    el("counts").textContent=d.stage_total?`${d.stage_done} / ${d.stage_total} ${d.stage_unit}${d.progress.target_step?` · 累计 ${d.progress.step}/${d.progress.target_step}`:""}`:d.phase_label;
    el("worker").textContent=d.worker_running===true?"运行中":d.worker_running===false?"已退出":"未知";
    el("age").textContent=d.status_age_seconds==null?"尚无更新时间":`${Math.round(d.status_age_seconds)}秒前更新`;
    el("eta").textContent=d.eta_seconds==null?"计算中":`${Math.ceil(d.eta_seconds/60)} 分钟`;
    el("checkpoint").textContent=d.checkpoint?`step ${d.checkpoint.step}`:"尚无本阶段权重";
    const m=d.progress.metrics||d.metrics?.at(-1)||{};
    const coverage=d.progress.coverage;
    if(el("coverage"))el("coverage").textContent=coverage?`累计监督 ${coverage.supervised_hours.toFixed(3)} 小时 · 去重覆盖 ${coverage.unique_hours.toFixed(3)} 小时 · ${coverage.recordings} 条录音 / ${coverage.speakers} 位说话人。当前缓存遍历进度 ${coverage.pass_percent.toFixed(2)}%，已完成 ${coverage.completed_passes} 轮。`:"当前任务尚未提供覆盖记录。";
    for(const key of ["mel","vq","seconds"]){const v=key==="mel"?(m.mel_l1??m.mel):m[key];el(key).textContent=typeof v==="number"?v.toFixed(key==="seconds"?2:4):"—";}
    el("updated").textContent=new Date(d.server_time_utc).toLocaleTimeString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false});
    const q=d.intelligibility;
    if(el("intelligibility"))el("intelligibility").textContent=q?.recognition_incomplete?`${q.variant_label}，第 ${q.checkpoint_step} 步评估：${q.utterances} 条中有 ${q.unscored_utterances} 条达到识别长度上限，整组尚无完整WER，不能认定清晰度通过。已完成子集的结果见项目报告。`:q?`${q.variant_label?q.variant_label+"，":""}第 ${q.checkpoint_step} 步评估：重建语音 WER ${(q.wer*100).toFixed(2)}%。${q.utterances} 条开发录音、${q.reference_words} 个参考词，累计 ${q.errors} 次词错误。${typeof q.reference_wer==="number"?`原录音 ${(q.reference_wer*100).toFixed(2)}%。`:""}${typeof q.previous_wer==="number"?`${q.previous_label||"旧22版"}为 ${(q.previous_wer*100).toFixed(2)}%。`:""}${q.screening_passed===false?"本轮仍未通过筛查。":""}尚未通过人工音质验收。` : "尚无本轮完整句辨词结果；训练集特征检查不等于完整句辨词评估。";
    if(!q&&d.diagnostic_comparison&&el("intelligibility")){
      const comparison=d.diagnostic_comparison,labels={objective_control:"原目标",cycle_candidate:"增加周期约束",learned_harmonic_extension:"增加音高激励",phase_reset_control:"片段重置相位",utterance_phase_candidate:"保持整句相位",reconstruction_control:"继续重建训练",standard_gan_candidate:"完整判别器GAN训练",expanded_full_train_gan:"201人训练池GAN续训",gan_control:"继续GAN训练",gan_cycle_candidate:"GAN加低频周期约束"};
      const percent=value=>typeof value==="number"?`${(value*100).toFixed(2)}%`:"未评估";
      el("intelligibility").textContent=`${comparison.label}：`+comparison.branches.map(b=>`${labels[b.name]||b.name}，${b.train_count||0}条训练录音WER ${percent(b.train_wer)}，${b.old_dev_count||0}条旧开发录音WER ${percent(b.old_dev_wer)}${b.fresh_dev_count?`，额外开发录音WER ${percent(b.fresh_dev_wer)}`:"，额外32条开发录音未评估"}。${b.failures.length?"自动筛查未通过。":"仍需人工音质验收。"}`).join(" ")+"训练录音成绩只用于检查模型能否学会重建；以上是已完成实验的结果，当前训练尚无新的终点评估。";
    }
    el("message").textContent=d.note?d.note.replace("页面辨词数字为最近完成的评估", "页面辨词数字对应卡片中标注的评估步数"):"准备特征 → 重建预训练 → GAN训练 → 导出开发集试听";
    const resourceNote=d.phase==="waiting_gpu"&&typeof d.progress.free_mib==="number"?`显卡剩余 ${Math.round(d.progress.free_mib)} MiB，使用率 ${d.progress.gpu_utilization}%；剩余显存至少4096 MiB且使用率不超过30%，持续30秒后自动开始。`:"";
    el("job").textContent=d.job;el("error").textContent=d.error?`错误（${d.failed_phase}）：${d.error}`:d.reason?`停止原因：${d.reason}`:resourceNote;
    plot(d.metrics);
  }catch(_){el("title").textContent="监控连接断开，旧数字不再实时";el("state").className="state warning";el("connection").textContent="连接断开";el("connection").className="connection lost";el("worker").textContent="未知";el("eta").textContent="未知";document.title="⚠ 监控连接断开 · 训练进度";}
  finally{setTimeout(poll,2000);}
}
poll();
