# 启动 Windows 侧本地 VLM 服务（Qwen3-VL-2B + GPU，OpenAI 兼容，端口 18080）
# 供 WSL2 + Docker 部署的 worker 容器调用（方案 A，见 docs/07）
#
# 用法（在 Windows 的 Anaconda Prompt 里，先 conda activate desk-yolo）：
#   cd C:\Users\Lenovo\Desktop\YOLOvsMODEL
#   powershell -ExecutionPolicy Bypass -File Deploy\start_vlm_windows.ps1
# 或直接用：
#   python Code\local_vlm_server.py --host 0.0.0.0 --port 18080
# 看到 "[vlm] Ready: http://0.0.0.0:18080/v1" 后保持窗口开着。
Set-Location (Split-Path $PSScriptRoot -Parent)
& python Code\local_vlm_server.py --host 0.0.0.0 --port 18080
