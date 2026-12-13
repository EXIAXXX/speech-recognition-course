@echo off
cd /d "%~dp0"
echo Starting the local-only speech anonymization demo at http://127.0.0.1:8767/
echo Keep the training job paused. Press Ctrl+C in this window to stop the demo.
if exist weights\model.pt (
  .venv\Scripts\python.exe -m vqanon.demo_server --checkpoint weights/model.pt --pool weights/speaker_pool.pt
) else (
  .venv\Scripts\python.exe -m vqanon.demo_server
)
