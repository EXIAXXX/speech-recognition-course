# 在华为云运行网页匿名化

云端演示只需加载推理权重。已在 Windows 本地屏蔽 CUDA，使用独立权重包实测网页上传 6.96 秒录音，约 18 秒后取得 16 kHz 匿名音频。Linux 实例的耗时需现场记录。

1. 准备可登录的华为云 x86_64 Linux 实例，安装 Python 3.10、venv、libsndfile 和 unzip。用 SSH 登录。保留实例所在控制台的名称、配置和地域供答辩展示。
2. 把本地交付中的 source_reviewed.zip 和 inference_weights_local.zip 上传到服务器同一目录，进入此目录运行以下命令。首次安装依赖需要联网。

~~~bash
mkdir -p a086/weights
unzip -oq source_reviewed.zip -d a086
unzip -oq inference_weights_local.zip -d a086/weights
cd a086
bash cloud/run_cpu_demo.sh
~~~

3. 服务启动后，在自己的电脑另开终端，替换登录名和地址后执行 `ssh -N -L 18767:127.0.0.1:8767 用户名@当前实例公网IP`。打开 http://127.0.0.1:18767/ 。浏览器经 SSH 把请求送到云服务器，实例仅需开放 SSH。
4. 上传一条 WAV，选择随机 F0 和固定种子，生成并下载。保存网页截图、服务器日志、下载音频和对应运行 ID，以便复核云端执行。演示完成后在服务器进程终端按 Ctrl+C，按实际计费方式处理实例。

旧训练实例已释放。独立云端验收记录需要在实际实例上生成。

