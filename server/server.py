#!/usr/bin/env python3
"""Stream Enhancer 本地推理服务。

浏览器扩展把视频帧(JPEG)经 WebSocket 发来 -> 降噪 -> (可选)模型增强/超分 -> 回传 JPEG。

画面降噪的诊断输出(这里的噪声指画面噪声; 本服务不处理音频, 音频方向的主动降噪见 README):
  1. 降噪后的画面   view=enhanced (关掉 enhance 就是纯降噪输出)
  2. 画面噪声图     view=noise    (输入 - 降噪后, 放大后以 128 灰为零点)
  3. 画面噪声 σ     每帧随响应头返回, 是对输入帧噪声标准差的估计(0-255 灰度级)

协议(同一条 WebSocket, 数值均为大端):
  C->S 文本   {"type":"hello","token":"..."}                        必须是第一条
  C->S 文本   {"type":"config","denoise":0..1,"enhance":bool,"view":"enhanced"|"noise"}
  C->S 二进制 [uint32 帧号][JPEG]
  S->C 文本   {"type":"ready",...}
  S->C 二进制 [uint32 帧号][float32 噪声σ][float32 服务端耗时ms][JPEG]
  S->C 文本   {"type":"error","id":帧号,"msg":"..."}
"""
import argparse
import asyncio
import json
import logging
import os
import secrets
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

try:
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed
except ImportError:
    raise SystemExit("需要 websockets>=13:  pip install -U websockets")

log = logging.getLogger("ses")
HDR = struct.Struct(">Iff")  # 帧号, 噪声σ, 服务端耗时(ms)
MAX_PIXELS = 4096 * 2304  # 单帧输入像素上限, 防止异常大图
TOKEN_FILE = Path.home() / ".stream_enhancer_token"


# ───────────────────────── 模型 ─────────────────────────
def pick_providers(pref):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    want = {
        "auto": ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"],
        "cuda": ["CUDAExecutionProvider"],
        "dml": ["DmlExecutionProvider"],
        "coreml": ["CoreMLExecutionProvider"],
        "cpu": [],
    }[pref]
    return [p for p in want if p in avail] + ["CPUExecutionProvider"]


class OnnxImageModel:
    """单输入图像模型: NCHW, RGB, 0..1, H/W 为动态维度。

    输入 3 通道: 普通降噪/增强/超分模型。
    输入 4 通道: RGB + 噪声级图 (DRUNet 风格), 噪声级由 __call__ 的 level 给出。
    输出尺寸 = 输入 x scale (scale 在启动时自动探测)。
    """

    def __init__(self, path, provider="auto", pad_multiple=8):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = pick_providers(provider)
        if "DmlExecutionProvider" in providers:  # DirectML 官方建议
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if not Path(path).is_file():
            raise SystemExit(f"找不到模型文件: {path}")
        self.path = path
        self.sess = ort.InferenceSession(path, so, providers=providers)
        inputs = self.sess.get_inputs()
        if len(inputs) != 1:
            raise SystemExit(f"{path}: 只支持单输入模型(当前 {len(inputs)} 个输入)")
        inp = inputs[0]
        shp = inp.shape
        if len(shp) != 4:
            raise SystemExit(f"{path}: 需要 NCHW 四维输入, 实际是 {shp}")
        if any(isinstance(d, int) and d > 0 for d in shp[2:]):
            raise SystemExit(f"{path}: 输入宽高是固定值 {shp}, 请导出成动态 H/W (dynamic_axes)")
        self.name = inp.name
        self.ch = shp[1] if isinstance(shp[1], int) else 3
        if self.ch not in (3, 4):
            raise SystemExit(f"{path}: 只支持 3 通道(RGB)或 4 通道(RGB+噪声级图)输入, 实际 {self.ch}")
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        self.pad = max(1, int(pad_multiple))
        self.providers = self.sess.get_providers()
        self.scale = 1
        probe = self(np.full((64, 64, 3), 128, np.uint8))
        self.scale = max(1, round(probe.shape[0] / 64))

    def __call__(self, rgb, level=0.0):
        h, w = rgb.shape[:2]
        ph, pw = (-h) % self.pad, (-w) % self.pad
        if ph or pw:
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        x = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]
        if self.ch == 4:
            m = np.full((1, 1, x.shape[2], x.shape[3]), level, np.float32)
            x = np.concatenate([x, m], axis=1)
        x = np.ascontiguousarray(x, dtype=self.dtype)
        y = np.asarray(self.sess.run(None, {self.name: x})[0], dtype=np.float32)
        y = y[0].transpose(1, 2, 0)
        s = max(1, round(y.shape[0] / x.shape[2]))
        y = y[: h * s, : w * s]
        return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class ClassicDenoiser:
    """没有降噪模型时的兜底: 运动自适应时域递归滤波 + 轻度双边滤波。"""

    def __init__(self):
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, rgb, s):
        sp = cv2.bilateralFilter(rgb, 5, 6 + 24 * s, 3)
        cur = sp.astype(np.float32)
        if self.prev is None or self.prev.shape != cur.shape:
            self.prev = cur
            return sp
        diff = cv2.GaussianBlur(np.abs(cur - self.prev).mean(axis=2), (0, 0), 2.0)
        w = np.clip(1.0 - diff / (8.0 + 16.0 * s), 0.0, 1.0) * (0.9 * s)  # 运动越大, 越少用上一帧
        w = w[..., None]
        out = cur * (1.0 - w) + self.prev * w
        self.prev = out
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ───────────────────────── 画面噪声诊断 ─────────────────────────
_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)  # Immerkaer 噪声估计核


def estimate_sigma(rgb):
    """噪声标准差估计(0-255 灰度级)。核对白噪声的响应方差为 36σ², 用中位数抗边缘干扰。"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if min(g.shape) < 8:
        return 0.0
    c = cv2.filter2D(g, cv2.CV_32F, _K)[1:-1:2, 1:-1:2]
    return float(np.median(np.abs(c)) / (0.6745 * 6.0))


def noise_map(rgb, den, gain):
    """画面噪声图: (输入 - 降噪后) 的亮度分量, x gain, 以 128 灰为零点。"""
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    b = cv2.cvtColor(den, cv2.COLOR_RGB2GRAY).astype(np.int16)
    v = np.clip(128 + (a - b) * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(v, cv2.COLOR_GRAY2RGB)


# ───────────────────────── 每条连接一个流水线 ─────────────────────────
class Pipeline:
    def __init__(self, models, args):
        self.m = models
        self.args = args
        self.cfg = {"denoise": 0.5, "enhance": True, "view": "enhanced"}
        self.classic = ClassicDenoiser()
        self.jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
        if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):  # 回传帧用 4:4:4, 色彩更干净
            self.jpeg_params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        self.warned_clamp = False

    def configure(self, c):
        if "denoise" in c:
            self.cfg["denoise"] = min(1.0, max(0.0, float(c["denoise"])))
        if "enhance" in c:
            self.cfg["enhance"] = bool(c["enhance"])
        if c.get("view") in ("enhanced", "noise"):
            self.cfg["view"] = c["view"]

    def _denoise(self, rgb, s):
        if s <= 0.01:
            self.classic.reset()
            return rgb
        dm = self.m["denoise"]
        if dm is None:
            return self.classic(rgb, s)
        if dm.ch == 4:  # 噪声级 = 强度 x 50 (0-255 灰度级) / 255
            return dm(rgb, level=s * 50.0 / 255.0)
        den = dm(rgb)
        return den if s >= 0.99 else cv2.addWeighted(den, s, rgb, 1.0 - s, 0)

    def _enhance(self, rgb):
        em = self.m["enhance"]
        h, w = rgb.shape[:2]
        lim = self.args.max_out_height
        if h * em.scale > lim:  # 输出过大会爆显存/拖垮帧率, 先缩小输入
            k = lim / (h * em.scale)
            if not self.warned_clamp:
                log.warning("输出高度 %d 超过上限 %d, 已自动缩小输入(想要更高请调大 --max-out-height)", h * em.scale, lim)
                self.warned_clamp = True
            rgb = cv2.resize(rgb, (max(2, int(w * k)), max(2, int(h * k))), interpolation=cv2.INTER_AREA)
        return em(rgb)

    def process(self, jpg):
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("无法解码 JPEG")
        if bgr.shape[0] * bgr.shape[1] > MAX_PIXELS:
            raise ValueError("帧太大")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sigma = estimate_sigma(rgb)
        den = self._denoise(rgb, self.cfg["denoise"])
        if self.cfg["view"] == "noise":
            out = noise_map(rgb, den, self.args.noise_gain)
        elif self.cfg["enhance"] and self.m["enhance"] is not None:
            out = self._enhance(den)
        else:
            out = den
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), self.jpeg_params)
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return enc.tobytes(), sigma


# ───────────────────────── WebSocket 服务 ─────────────────────────
def load_token(cli_token):
    if cli_token:
        return cli_token
    if TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text().strip()
        if t:
            return t
    t = secrets.token_urlsafe(16)
    TOKEN_FILE.write_text(t)
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
    return t


async def run_server(args, models, token):
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)  # 推理串行, 多标签页共用同一组模型
    info = {
        "type": "ready",
        "enhance_model": models["enhance"] is not None,
        "denoise_model": models["denoise"] is not None,
        "scale": models["enhance"].scale if models["enhance"] else 1,
    }

    async def handler(ws):
        peer = ws.remote_address
        try:  # 第一条必须是带令牌的 hello, 否则断开(防止网页脚本随意连本机服务)
            msg = json.loads(await asyncio.wait_for(ws.recv(), 5))
            ok = (
                isinstance(msg, dict)
                and msg.get("type") == "hello"
                and secrets.compare_digest(str(msg.get("token", "")).encode(), token.encode())
            )
        except Exception:
            ok = False
        if not ok:
            await ws.close(4401, "bad token")
            return
        pipe = Pipeline(models, args)
        await ws.send(json.dumps(info))
        log.info("已连接 %s", peer)
        try:
            async for m in ws:
                if isinstance(m, str):
                    try:
                        pipe.configure(json.loads(m))
                    except Exception as e:
                        await ws.send(json.dumps({"type": "error", "msg": f"config: {e}"}))
                    continue
                if len(m) < 8:
                    continue
                fid = struct.unpack(">I", m[:4])[0]
                t0 = time.perf_counter()
                try:
                    out, sigma = await loop.run_in_executor(pool, pipe.process, bytes(m[4:]))
                except Exception as e:
                    log.warning("帧 %d 处理失败: %s", fid, e)
                    await ws.send(json.dumps({"type": "error", "id": fid, "msg": str(e)}))
                    continue
                ms = (time.perf_counter() - t0) * 1000.0
                await ws.send(HDR.pack(fid, sigma, ms) + out)
        except ConnectionClosed:
            pass
        finally:
            log.info("已断开 %s", peer)

    async with serve(handler, args.host, args.port, max_size=16 * 1024 * 1024, ping_interval=20, ping_timeout=30) as server:
        await server.serve_forever()


def warm_up(models, args):
    """用合成帧把整条流水线跑一遍, 避免第一帧出现一次性的初始化卡顿。
    先用很小的帧(大倍率模型在 CPU 上跑大图要很久); 只有小帧很快跑完时, 才追加一次常见尺寸的预热。"""
    pipe = Pipeline(models, args)
    rng = np.random.default_rng(0)
    for (h, w) in ((90, 160), (360, 640)):
        jpg = cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))[1].tobytes()
        t0 = time.perf_counter()
        for c in ({"view": "enhanced", "enhance": True}, {"view": "noise"}):
            pipe.configure({"denoise": 0.5, **c})
            pipe.process(jpg)
        if time.perf_counter() - t0 > 0.3:
            break


def parse_args():
    ap = argparse.ArgumentParser(description="Stream Enhancer 本地推理服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("SES_TOKEN"), help="默认读取/生成 ~/.stream_enhancer_token")
    ap.add_argument("--enhance-model", help="增强/超分 ONNX (NCHW, RGB, 0..1, 动态 H/W)")
    ap.add_argument("--denoise-model", help="降噪 ONNX (输出与输入同尺寸; 3 通道, 或 4 通道=RGB+噪声级图)")
    ap.add_argument("--provider", choices=["auto", "cuda", "dml", "coreml", "cpu"], default="auto")
    ap.add_argument("--pad-multiple", type=int, default=8, help="输入宽高补齐到该倍数(部分模型要求 8/16/32)")
    ap.add_argument("--max-out-height", type=int, default=2160, help="增强后输出高度上限, 超过则先缩小输入")
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--noise-gain", type=float, default=8.0, help="画面噪声图的放大倍数")
    return ap.parse_args()


def main():
    try:  # 日文/中文 Windows 控制台编码不一致时不要因打印而崩溃
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    token = load_token(args.token)

    models = {"enhance": None, "denoise": None}
    if args.enhance_model:
        models["enhance"] = OnnxImageModel(args.enhance_model, args.provider, args.pad_multiple)
    if args.denoise_model:
        m = OnnxImageModel(args.denoise_model, args.provider, args.pad_multiple)
        if m.scale != 1:
            raise SystemExit("降噪模型的输出尺寸必须与输入相同(scale=1)")
        models["denoise"] = m

    print("正在预热模型…", flush=True)
    try:
        warm_up(models, args)
    except Exception as e:  # 预热失败不阻止启动, 但提前提示, 省得到浏览器里才发现
        log.warning("预热失败(服务仍会启动): %s", e)

    print("Stream Enhancer 本地服务")
    print(f"  地址     ws://{args.host}:{args.port}")
    print(f"  令牌     {token}   (在扩展弹窗里粘贴一次即可)")
    e, d = models["enhance"], models["denoise"]
    print(f"  增强模型 {args.enhance_model} (x{e.scale}, {e.providers[0]})" if e else "  增强模型 未加载(只做降噪)")
    print(f"  降噪模型 {args.denoise_model} ({d.providers[0]})" if d else "  降噪模型 未加载(使用内置时域+双边滤波)")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("  注意: 监听的不是本机回环地址, 局域网内的设备也能连接(仍需令牌)")
    try:
        asyncio.run(run_server(args, models, token))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
