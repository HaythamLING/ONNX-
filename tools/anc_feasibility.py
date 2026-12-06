#!/usr/bin/env python3
"""主动降噪(ANC)可行性仿真: 环路延迟到底能让降噪量掉到多少?

场景(对网页来说已经是最理想的情况):
  - 前馈 ANC: 参考麦克风听到噪声 r(n), 控制器据此算出反相信号, 经扬声器传到耳边;
  - 耳边有误差麦克风, 扬声器->耳朵的路径完全已知(现实中网页两样都没有);
  - 控制器取"最优因果 FIR"(128 抽头), 即任何自适应算法(FxLMS 等)能达到的上限。

反相信号从算出到抵达耳边要经过 horizon 个采样的环路延迟, 所以控制器必须
"提前预测" horizon 个采样之后的噪声, 降噪量就是线性预测增益。
  - 稳态单频嗡嗡声可预测, 延迟再大也能压下去(收敛之后);
  - 宽带噪声(风扇/车噪/人声)不可预测, 延迟一大就压不动。

用法: python anc_feasibility.py        (只依赖 numpy, 约十几秒)
"""
import numpy as np

FS = 8000          # 仿真采样率 (Hz); 低频噪声才是 ANC 的主战场
N_TAPS = 128       # 控制器抽头数 (16 ms 的历史)
SECONDS = 10


def tonal_hum(rng, n):
    """100/200/300 Hz 的工频类嗡嗡声 + -40 dB 的宽带底噪。"""
    t = np.arange(n) / FS
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in (100, 200, 300))
    return x + rng.normal(0, np.sqrt(1.5 * 1e-4), n)


def onepole(x, fc):
    a = np.exp(-2 * np.pi * fc / FS)
    y = np.empty_like(x)
    s = 0.0
    for i, v in enumerate(x):
        s = a * s + (1 - a) * v
        y[i] = s
    return y


def rumble(rng, n):
    """平滑谱的低频宽带噪声(风扇/道路轰鸣类): 两级 300 Hz 低通 + -30 dB 的宽带成分。"""
    x = onepole(onepole(rng.normal(0, 1, n), 300), 300)
    x /= x.std()
    return x + rng.normal(0, 10 ** (-30 / 20), n)


def attenuation_db(r, horizon, n_taps=N_TAPS):
    """最优因果控制器的降噪量(dB): 用 r(n)..r(n-n_taps+1) 线性预测 r(n+horizon)。"""
    win = np.lib.stride_tricks.sliding_window_view(r, n_taps)
    m = len(r) - n_taps - horizon + 1
    X = np.ascontiguousarray(win[:m])
    y = r[n_taps - 1 + horizon: n_taps - 1 + horizon + m]
    R = X.T @ X / m
    p = X.T @ y / m
    R += np.eye(n_taps) * 1e-9 * np.trace(R) / n_taps
    w = np.linalg.solve(R, p)
    err = np.mean((y - X @ w) ** 2)
    return 10 * np.log10(np.mean(y ** 2) / max(err, 1e-30))


def main():
    rng = np.random.default_rng(0)
    n = FS * SECONDS
    delays_ms = [0.125, 2, 10, 30, 60]
    print(f"最优因果控制器的降噪量 (dB), 环路延迟 = 算出反相信号到它抵达耳边的总时间")
    print(f"{'噪声类型':<28}" + "".join(f"{d:>9g} ms" for d in delays_ms))
    for name, sig in (("稳态嗡嗡声 100/200/300 Hz", tonal_hum(rng, n)), ("宽带低频噪声(风扇/车噪类)", rumble(rng, n))):
        row = [attenuation_db(sig, int(round(d * FS / 1000))) for d in delays_ms]
        print(f"{name:<24}" + "".join(f"{v:>12.1f}" for v in row))
    print("\n0.125 ms 约等于 ANC 耳机的数字链路; 浏览器的音频往返通常在几十毫秒。")


if __name__ == "__main__":
    main()
