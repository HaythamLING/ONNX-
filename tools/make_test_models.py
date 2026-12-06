#!/usr/bin/env python3
"""生成几个"假"ONNX模型, 用来在没有真实模型时验证整条链路 (需要 pip install onnx)。
  blur3x3.onnx      3x3 均值模糊, 当作降噪模型
  up2x.onnx         双线性 2 倍放大, 当作超分模型
  drunet_like.onnx  4 通道输入(RGB+噪声级图)的恒等模型, 用来测试 4 通道路径
用法: python make_test_models.py [输出目录]
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def save(nodes, inits, in_ch, path):
    g = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, in_ch, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "oh", "ow"])],
        inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    print("写入", path)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)

    k = numpy_helper.from_array(np.full((3, 1, 3, 3), 1 / 9, np.float32), "W")
    save(
        [helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=3)],
        [k], 3, out / "blur3x3.onnx",
    )

    sc = numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales")
    save([helper.make_node("Resize", ["input", "", "scales"], ["output"], mode="linear")], [sc], 3, out / "up2x.onnx")

    w = np.zeros((3, 4, 1, 1), np.float32)
    for i in range(3):
        w[i, i, 0, 0] = 1.0
    save(
        [helper.make_node("Conv", ["input", "W"], ["output"], kernel_shape=[1, 1])],
        [numpy_helper.from_array(w, "W")], 4, out / "drunet_like.onnx",
    )


if __name__ == "__main__":
    main()
