#!/usr/bin/env python3
"""把 Real-ESRGAN 的紧凑模型(SRVGGNetCompact)转成插件能用的 ONNX, 不需要安装 PyTorch。

适用: realesr-general-x4v3.pth (通用, 自带降噪)、realesr-animevideov3.pth (动漫视频)
      以及其他 act_type=prelu 的 SRVGGNetCompact 权重。
依赖: numpy, onnx          pip install numpy onnx

用法:
  python convert_srvgg.py realesr-general-x4v3.pth models/realesr-general-x4v3.onnx
  python convert_srvgg.py realesr-animevideov3.pth models/realesr-animevideov3.onnx

通用模型还能调节自带的降噪强度(与官方 --denoise_strength 相同, 是两份权重的线性插值):
  python convert_srvgg.py realesr-general-x4v3.pth models/general-dn05.onnx \\
         --wdn realesr-general-wdn-x4v3.pth --denoise-strength 0.5
  (1 = 降噪最强, 0 = 只保留很弱的降噪)

权重来自官方发布页: https://github.com/xinntao/Real-ESRGAN/releases (BSD-3-Clause)。
加载 .pth 时只允许 3 种对象(张量重建函数、FloatStorage、OrderedDict), 其余一律拒绝,
所以不会像直接 pickle.load 那样执行文件里的任意代码。
"""
import argparse
import collections
import io
import pickle
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64}


class _Storage:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * storage.itemsize for s in stride)
    )
    return np.array(view)


class _SafeUnpickler(pickle.Unpickler):
    def __init__(self, data, zf, prefix):
        super().__init__(io.BytesIO(data))
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if module == "torch" and name in _DTYPES:
            return _Storage(name)
        raise pickle.UnpicklingError(f"文件里含有不允许的对象 {module}.{name}, 已拒绝加载")

    def persistent_load(self, pid):
        tag, stype, key, _loc, numel = pid[:5]
        if tag != "storage":
            raise pickle.UnpicklingError("不支持的持久化对象")
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=_DTYPES[stype.name], count=numel)


def load_state_dict(path):
    if not zipfile.is_zipfile(path):
        raise SystemExit(f"{path}: 不是新版(zip 格式)的 .pth 文件")
    zf = zipfile.ZipFile(path)
    pkl = next((n for n in zf.namelist() if n.endswith("data.pkl")), None)
    if pkl is None:
        raise SystemExit(f"{path}: 找不到 data.pkl")
    prefix = pkl.rsplit("/", 1)[0] if "/" in pkl else ""
    try:
        obj = _SafeUnpickler(zf.read(pkl), zf, prefix).load()
    except pickle.UnpicklingError as e:
        raise SystemExit(f"{path}: {e}")
    sd = obj.get("params_ema", obj.get("params", obj)) if isinstance(obj, dict) else obj
    return {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}


def build_onnx(sd, out_path):
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("body.")})
    if not idx or idx != list(range(len(idx))) or len(idx) % 2 == 0:
        raise SystemExit("权重结构不是 SRVGGNetCompact(prelu) 的样子, 无法转换")
    nodes, inits = [], []
    prev = "input"
    for i in idx:
        w = sd[f"body.{i}.weight"]
        if i % 2 == 0:  # 卷积
            if w.ndim != 4 or w.shape[2:] != (3, 3):
                raise SystemExit(f"body.{i} 不是 3x3 卷积")
            inits += [numpy_helper.from_array(w, f"W{i}"), numpy_helper.from_array(sd[f"body.{i}.bias"], f"B{i}")]
            nodes.append(helper.make_node("Conv", [prev, f"W{i}", f"B{i}"], [f"c{i}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        else:  # PReLU, 每通道一个斜率
            if w.ndim != 1:
                raise SystemExit(f"body.{i} 不是 PReLU, 暂只支持 act_type=prelu")
            inits.append(numpy_helper.from_array(w.reshape(-1, 1, 1), f"S{i}"))
            nodes.append(helper.make_node("PRelu", [prev, f"S{i}"], [f"c{i}"]))
        prev = f"c{i}"

    out_ch = sd[f"body.{idx[-1]}.weight"].shape[0]
    up = int(round((out_ch / 3) ** 0.5))
    if up * up * 3 != out_ch:
        raise SystemExit(f"最后一层输出通道 {out_ch} 不是 3*r*r")
    inits.append(numpy_helper.from_array(np.array([1, 1, up, up], np.float32), "scales"))
    # PixelShuffle == DepthToSpace(CRD); F.interpolate(nearest) == Resize(asymmetric, floor)
    nodes.append(helper.make_node("DepthToSpace", [prev], ["ps"], blocksize=up, mode="CRD"))
    nodes.append(helper.make_node("Resize", ["input", "", "scales"], ["base"], mode="nearest",
                                  coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
    nodes.append(helper.make_node("Add", ["ps", "base"], ["output"]))

    g = helper.make_graph(
        nodes, "srvgg_compact",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "oh", "ow"])],
        inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    n_conv = len(idx) // 2 + 1
    macs = sum(int(np.prod(sd[f"body.{i}.weight"].shape)) for i in idx if i % 2 == 0)
    return up, n_conv, macs


def main():
    ap = argparse.ArgumentParser(description="Real-ESRGAN 紧凑模型 .pth -> ONNX (无需 PyTorch)")
    ap.add_argument("pth")
    ap.add_argument("onnx")
    ap.add_argument("--wdn", help="realesr-general-wdn-x4v3.pth, 与主权重插值以调节降噪强度")
    ap.add_argument("--denoise-strength", type=float, default=1.0, help="0..1, 仅与 --wdn 一起使用")
    a = ap.parse_args()

    sd = load_state_dict(a.pth)
    if a.wdn:
        s = min(1.0, max(0.0, a.denoise_strength))
        sd_w = load_state_dict(a.wdn)
        if sd.keys() != sd_w.keys():
            raise SystemExit("两份权重的结构不一致")
        sd = {k: s * v + (1.0 - s) * sd_w[k] for k, v in sd.items()}
        print(f"已按降噪强度 {s:.2f} 混合两份权重")
    up, n_conv, macs = build_onnx(sd, a.onnx)
    print(f"写入 {a.onnx}: {n_conv} 层卷积, 放大 x{up}, 每个输入像素约 {macs / 1e6:.2f} M 次乘加")
    print(f"  参考: 输入 480x270 时约 {macs * 480 * 270 / 1e9:.0f} G 次乘加/帧")


if __name__ == "__main__":
    main()
