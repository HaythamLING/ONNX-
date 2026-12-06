Real-ESRGAN general x4v3 (SRVGGNetCompact) — ONNX
================================================

Model:    realesr-general-x4v3.pth
Source:   https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0
License:  BSD-3-Clause (see LICENSE-Real-ESRGAN.txt)
Converted with: tools/convert_srvgg.py
Scale:    4x, dynamic H/W, RGB, NCHW, 0-1

Recommended settings
--------------------
- 画面高度上限: 270p (4x model; 270p -> 1080p output)
- 启动服务.bat passes --max-out-height 1080 for this model.
- GPU: install onnxruntime-directml (recommended on Windows)
- CPU fallback is much slower (~2 s/frame at 270p); not recommended

If .venv is rebuilt
-------------------
Install DirectML instead of the CPU runtime:
  .venv\Scripts\python.exe -m pip uninstall -y onnxruntime
  .venv\Scripts\python.exe -m pip install onnxruntime-directml

This folder is scanned by 启动服务.bat for models\SR.onnx.
