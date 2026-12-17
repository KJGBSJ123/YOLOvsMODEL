"""Code/inference —— 推理与对比的公共模块（第三阶段 Web 后端复用）。

模块划分：
    common.py     类别表、JSON 解析、类别对齐、GT 读取
    yolo_engine.py  YOLOv8 检测（本地 CPU/GPU）
    vlm_api.py     视觉大模型（OpenAI 兼容 API：智谱 GLM-4V-Flash / 百炼 / 硅基流动 等）
    render.py      并排对比图（PIL 绘制）
    pipeline.py    单张图完整流程（YOLO + VLM + GT + 指标 + 落盘）
"""
