#!/usr/bin/env python3
"""不用浏览器的联调脚本: 生成带噪测试图 -> 发给 server -> 保存结果, 打印噪声σ/耗时/分辨率。
用法: python test_client.py [--port 8765] [--image 你的截图.png] [--sigma 8] [--denoise 0.7] [--frames 5] [--out .]
"""
import argparse
import asyncio
import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from websockets.asyncio.client import connect

TOKEN_FILE = Path.home() / ".stream_enhancer_token"


def synth(w, h, sigma, seed):
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(40, 215, w, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(40, 215, h, dtype=np.uint8)[:, None]
    img[..., 2] = 110
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (240, 240, 240), -1)
    cv2.rectangle(img, (w // 8, h // 8), (w // 3, h // 3), (20, 20, 20), 3)
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=None)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--sigma", type=float, default=8.0, help="合成噪声标准差")
    ap.add_argument("--denoise", type=float, default=0.7)
    ap.add_argument("--image", default=None, help="用这张图片代替合成测试图(可以是你自己的截图)")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    token = a.token if a.token is not None else TOKEN_FILE.read_text().strip()
    out_dir = Path(a.out)
    real = None
    if a.image:
        real = cv2.imread(a.image)
        if real is None:
            raise SystemExit(f"读不了图片: {a.image}")

    async with connect(f"ws://{a.host}:{a.port}", max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "token": token}))
        print("ready:", await ws.recv())
        fid = 0
        for view in ("enhanced", "noise"):
            await ws.send(json.dumps({"type": "config", "denoise": a.denoise, "enhance": True, "view": view}))
            img = None
            for _ in range(a.frames):
                fid += 1
                frame = real if real is not None else synth(a.w, a.h, a.sigma, fid)
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                t0 = time.perf_counter()
                await ws.send(struct.pack(">I", fid) + jpg.tobytes())
                m = await ws.recv()
                if isinstance(m, str):
                    print("error:", m)
                    continue
                rid, sigma, ms = struct.unpack(">Iff", m[:12])
                img = cv2.imdecode(np.frombuffer(m[12:], np.uint8), cv2.IMREAD_COLOR)
                rtt = (time.perf_counter() - t0) * 1000
                print(f"{view:8s} id={rid} out={img.shape[1]}x{img.shape[0]} sigma_in={sigma:.2f} server={ms:.0f}ms rtt={rtt:.0f}ms")
            if img is not None:
                cv2.imwrite(str(out_dir / f"out_{view}.jpg"), img)
    print("已保存 out_enhanced.jpg / out_noise.jpg")


if __name__ == "__main__":
    asyncio.run(main())
