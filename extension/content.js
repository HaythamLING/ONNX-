// Stream Enhancer: content script
// 找到页面里最大的 <video>, 把帧发给本机服务, 在原视频上叠加增强后的画面。
(() => {
  'use strict';
  if (window.__sesLoaded) return;
  window.__sesLoaded = true;

  const DEFAULTS = {
    serverUrl: 'ws://127.0.0.1:8765',
    token: '',
    denoise: 50, // 降噪强度 0-100
    enhance: true, // 是否运行增强/超分模型
    view: 'enhanced', // enhanced | noise | original
    maxH: 540, // 发给服务端的画面高度上限
  };
  const MAX_INFLIGHT = 2; // 同时在途的帧数
  const JPEG_QUALITY = 0.92;
  const STALE_MS = 800; // 播放中超过这么久没有新的增强帧, 就先露出原画

  let cfg = { ...DEFAULTS };
  const S = {
    enabled: false,
    video: null, canvas: null, ctx: null, ro: null, vfc: 0, supTimer: 0,
    cap: null, capCtx: null, capturing: false, tiny: null, tctx: null,
    ws: null, ready: false, info: null, retryTimer: 0,
    inflight: 0, nextId: 1, lastDrawn: 0, sentAt: new Map(), lastActivity: 0,
    frameNo: 0, blackRun: 0, drm: false, blocked: '',
    lat: 0, fps: 0, fpsCount: 0, fpsT0: 0, sigma: null, serverMs: 0, outW: 0, outH: 0,
    lastDraw: 0, msg: '',
  };

  // ───────── 状态 / 配置 ─────────
  function status() {
    return {
      enabled: S.enabled,
      attached: !!S.video,
      connected: S.ready,
      view: cfg.view,
      msg: S.drm ? '画面全黑：可能是 DRM 受保护的视频，无法增强' : S.blocked || S.msg,
      latency: Math.round(S.lat),
      fps: Math.round(S.fps * 10) / 10,
      sigma: S.sigma,
      serverMs: Math.round(S.serverMs),
      out: S.outW ? S.outW + '×' + S.outH : '',
      info: S.info,
    };
  }

  function onStorageChanged(changes, area) {
    if (area !== 'local') return;
    let reconnect = false;
    for (const k of Object.keys(changes)) {
      if (!(k in DEFAULTS)) continue;
      const nv = changes[k].newValue === undefined ? DEFAULTS[k] : changes[k].newValue;
      if ((k === 'serverUrl' || k === 'token') && cfg[k] !== nv) reconnect = true;
      cfg[k] = nv;
    }
    if (!S.enabled) return;
    if (cfg.view === 'original') showCanvas(false);
    if (reconnect) {
      closeWs();
      connect();
    } else {
      sendConfig();
      kick();
    }
  }

  try {
    chrome.storage.local.get(DEFAULTS).then((v) => { cfg = { ...DEFAULTS, ...v }; });
    chrome.storage.onChanged.addListener(onStorageChanged);
  } catch (e) { /* 扩展刚被重载时旧脚本会失效, 忽略 */ }

  // ───────── 找视频 / 叠加层 ─────────
  function scoreOf(v) {
    if (v.readyState < 2 || !v.videoWidth) return 0;
    const r = v.getBoundingClientRect();
    const w = Math.min(r.right, innerWidth) - Math.max(r.left, 0);
    const h = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
    if (w <= 0 || h <= 0 || w * h < 120 * 80) return 0; // 忽略很小的视频(缩略图、广告角标)
    return w * h * (v.paused ? 1 : 3);
  }

  function pickVideo() {
    let best = null;
    let bs = 0;
    for (const v of document.querySelectorAll('video')) {
      const s = scoreOf(v);
      if (s > bs) { best = v; bs = s; }
    }
    return best;
  }

  const showCanvas = (on) => { if (S.canvas) S.canvas.style.display = on ? 'block' : 'none'; };

  // 让叠加层与 <video> 同位置同大小, 并沿用 object-fit / z-index / transform。
  // 叠加层是 video 的下一个兄弟节点: 在视频之上、播放器控件之下, 并且全屏时仍然可见。
  function syncBox() {
    const v = S.video;
    const c = S.canvas;
    if (!v || !c) return;
    const cs = getComputedStyle(v);
    const s = c.style;
    s.left = v.offsetLeft + 'px';
    s.top = v.offsetTop + 'px';
    s.width = v.offsetWidth + 'px';
    s.height = v.offsetHeight + 'px';
    s.objectFit = cs.objectFit;
    s.objectPosition = cs.objectPosition;
    s.zIndex = cs.zIndex === 'auto' ? '' : cs.zIndex;
    s.transform = cs.transform === 'none' ? '' : cs.transform;
    s.transformOrigin = cs.transformOrigin;
  }

  function attach(v) {
    detach();
    S.video = v;
    S.blocked = '';
    S.drm = false;
    S.blackRun = 0;
    S.lastDraw = 0;
    S.fps = 0;
    S.fpsCount = 0;
    S.fpsT0 = performance.now();
    const c = document.createElement('canvas');
    c.setAttribute('data-stream-enhancer', '');
    c.style.cssText = 'position:absolute;pointer-events:none;margin:0;padding:0;border:0;display:none;';
    v.insertAdjacentElement('afterend', c);
    S.canvas = c;
    S.ctx = c.getContext('2d', { alpha: false });
    S.ro = new ResizeObserver(syncBox);
    S.ro.observe(v);
    syncBox();
    loop();
    connect();
  }

  function detach() {
    const v = S.video;
    if (v && S.vfc) {
      try { v.cancelVideoFrameCallback(S.vfc); } catch (e) { /* ignore */ }
    }
    S.vfc = 0;
    if (S.ro) { S.ro.disconnect(); S.ro = null; }
    if (S.canvas) S.canvas.remove();
    S.canvas = null;
    S.ctx = null;
    S.video = null;
    closeWs();
    S.outW = 0;
    S.outH = 0;
    S.sigma = null;
  }

  function supervise() {
    if (!S.enabled) return;
    const best = pickVideo();
    if (best && best !== S.video && (!S.video || !S.video.isConnected || scoreOf(best) > 1.5 * scoreOf(S.video))) {
      attach(best);
    } else if (S.video && !S.video.isConnected) {
      detach();
    } else if (S.video && S.canvas) {
      if (S.canvas.previousElementSibling !== S.video) S.video.insertAdjacentElement('afterend', S.canvas);
      syncBox();
    }
    // 看门狗: 服务端一直不回帧时, 释放在途计数, 避免卡死
    if (S.inflight > 0 && performance.now() - S.lastActivity > 4000) {
      S.inflight = 0;
      S.sentAt.clear();
    }
  }

  function enable() {
    if (S.enabled) return;
    S.enabled = true;
    S.msg = '';
    // 打开增强时不要停在“原画”，否则用户会以为没生效
    if (cfg.view === 'original') {
      cfg.view = 'enhanced';
      try { chrome.storage.local.set({ view: 'enhanced' }); } catch (e) { /* ignore */ }
    }
    S.supTimer = setInterval(supervise, 1000);
    supervise();
  }

  function disable() {
    S.enabled = false;
    clearInterval(S.supTimer);
    detach();
    S.msg = '';
  }

  // ───────── 连接本地服务 ─────────
  function connect() {
    if (!S.enabled || !S.video || S.ws) return;
    clearTimeout(S.retryTimer);
    if (!cfg.token) {
      S.msg = '请先在弹窗里粘贴令牌（服务启动时会打印）';
      return;
    }
    let ws;
    try {
      ws = new WebSocket(cfg.serverUrl);
    } catch (e) {
      S.msg = '服务器地址无效';
      return;
    }
    ws.binaryType = 'arraybuffer';
    S.ws = ws;
    S.ready = false;
    S.msg = '正在连接本地服务…';
    ws.onopen = () => ws.send(JSON.stringify({ type: 'hello', token: cfg.token }));
    ws.onmessage = onSocketMessage;
    ws.onerror = () => {};
    ws.onclose = (ev) => {
      if (S.ws !== ws) return; // 主动关闭的不重试
      S.ws = null;
      S.ready = false;
      S.inflight = 0;
      S.sentAt.clear();
      showCanvas(false);
      if (ev.code === 4401) {
        S.msg = '令牌不正确，请在弹窗里重新粘贴';
        return;
      }
      S.msg = '连不上本地服务，正在重试…';
      if (S.enabled && S.video) S.retryTimer = setTimeout(connect, 2000);
    };
  }

  function closeWs() {
    clearTimeout(S.retryTimer);
    const ws = S.ws;
    S.ws = null;
    S.ready = false;
    S.inflight = 0;
    S.sentAt.clear();
    if (ws) {
      try { ws.close(); } catch (e) { /* ignore */ }
    }
  }

  function sendConfig() {
    if (!S.ws || !S.ready) return;
    S.ws.send(JSON.stringify({
      type: 'config',
      denoise: Number(cfg.denoise) / 100,
      enhance: !!cfg.enhance,
      view: cfg.view === 'noise' ? 'noise' : 'enhanced',
    }));
  }

  async function onSocketMessage(ev) {
    if (typeof ev.data === 'string') {
      let m;
      try { m = JSON.parse(ev.data); } catch (e) { return; }
      if (m.type === 'ready') {
        S.ready = true;
        S.info = m;
        S.msg = '';
        sendConfig();
        kick();
      } else if (m.type === 'error') {
        S.msg = '服务端：' + m.msg;
        if (m.id && S.sentAt.delete(m.id)) S.inflight = Math.max(0, S.inflight - 1);
      }
      return;
    }
    if (ev.data.byteLength < 12) return;
    // 响应: [uint32 帧号][float32 噪声σ][float32 服务端耗时ms][JPEG], 均为大端
    const dv = new DataView(ev.data);
    const id = dv.getUint32(0, false);
    const sigma = dv.getFloat32(4, false);
    const serverMs = dv.getFloat32(8, false);
    const t0 = S.sentAt.get(id);
    if (S.sentAt.delete(id)) S.inflight = Math.max(0, S.inflight - 1);
    S.lastActivity = performance.now();
    if (id <= S.lastDrawn || !S.canvas) return; // 迟到的旧帧直接丢弃
    let bmp;
    try {
      bmp = await createImageBitmap(new Blob([ev.data.slice(12)], { type: 'image/jpeg' }));
    } catch (e) { return; }
    if (id <= S.lastDrawn || !S.canvas) { bmp.close(); return; }
    S.lastDrawn = id;
    const c = S.canvas;
    if (c.width !== bmp.width || c.height !== bmp.height) {
      c.width = bmp.width;
      c.height = bmp.height;
    }
    S.ctx.drawImage(bmp, 0, 0);
    S.outW = bmp.width;
    S.outH = bmp.height;
    bmp.close();
    const now = performance.now();
    if (t0 !== undefined) S.lat = S.lat ? S.lat * 0.9 + (now - t0) * 0.1 : now - t0;
    S.sigma = sigma;
    S.serverMs = serverMs;
    S.lastDraw = now;
    S.fpsCount++;
    if (now - S.fpsT0 >= 1000) {
      S.fps = (S.fpsCount * 1000) / (now - S.fpsT0);
      S.fpsCount = 0;
      S.fpsT0 = now;
    }
    if (cfg.view !== 'original' && !S.drm && !S.blocked) showCanvas(true);
  }

  // ───────── 抓帧 ─────────
  function fail(e) {
    if (e && e.message === 'drop') return;
    if (e && e.name === 'SecurityError') {
      S.blocked = '这个视频跨域且没有 CORS 授权，浏览器不允许读取画面';
      showCanvas(false);
    } else {
      console.warn('[Stream Enhancer]', e);
    }
  }

  // 受 DRM 保护的视频(Netflix 等)画到 canvas 上是纯黑。每 10 帧取一个 8x4 缩略图判断。
  function looksBlack(v) {
    if (!S.tiny) {
      S.tiny = new OffscreenCanvas(8, 4);
      S.tctx = S.tiny.getContext('2d', { willReadFrequently: true });
    }
    S.tctx.drawImage(v, 0, 0, 8, 4);
    const d = S.tctx.getImageData(0, 0, 8, 4).data;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] > 3 || d[i + 1] > 3 || d[i + 2] > 3) return false;
    }
    return true;
  }

  async function capture() {
    const v = S.video;
    if (!v || S.capturing || !S.ws || !S.ready) return;
    const vw = v.videoWidth;
    const vh = v.videoHeight;
    if (!vw || !vh || v.readyState < 2) return;
    const k = Math.min(1, (Number(cfg.maxH) || 540) / vh);
    const w = Math.max(2, Math.round((vw * k) / 2) * 2);
    const h = Math.max(2, Math.round((vh * k) / 2) * 2);
    if (!S.cap || S.cap.width !== w || S.cap.height !== h) {
      S.cap = new OffscreenCanvas(w, h);
      S.capCtx = S.cap.getContext('2d', { alpha: false });
    }
    S.capturing = true;
    const id = S.nextId++;
    S.inflight++;
    S.sentAt.set(id, performance.now());
    S.lastActivity = performance.now();
    try {
      S.capCtx.drawImage(v, 0, 0, w, h);
      const blob = await S.cap.convertToBlob({ type: 'image/jpeg', quality: JPEG_QUALITY });
      const jpg = await blob.arrayBuffer();
      const ws = S.ws;
      if (!ws || !S.ready || ws.bufferedAmount > 4e6) throw new Error('drop');
      // 请求: [uint32 帧号(大端)][JPEG]
      const buf = new Uint8Array(4 + jpg.byteLength);
      new DataView(buf.buffer).setUint32(0, id, false);
      buf.set(new Uint8Array(jpg), 4);
      ws.send(buf);
    } catch (e) {
      S.inflight = Math.max(0, S.inflight - 1);
      S.sentAt.delete(id);
      fail(e);
    } finally {
      S.capturing = false;
    }
  }

  function onFrame() {
    const v = S.video;
    if (!v) return;
    if (++S.frameNo % 10 === 0) {
      try {
        S.blackRun = looksBlack(v) ? S.blackRun + 1 : 0;
        S.drm = S.blackRun >= 10;
      } catch (e) { fail(e); }
    }
    if (cfg.view === 'original' || S.drm || S.blocked) { showCanvas(false); return; }
    if (!v.paused && performance.now() - S.lastDraw > STALE_MS) showCanvas(false);
    if (S.ready && S.inflight < MAX_INFLIGHT) capture();
  }

  function loop() {
    const v = S.video;
    if (!v) return;
    S.vfc = v.requestVideoFrameCallback(() => {
      if (S.video !== v) return;
      onFrame();
      loop();
    });
  }

  // 暂停时没有新帧回调: 设置变化后主动出一帧
  function kick() {
    const v = S.video;
    if (S.enabled && v && S.ready && v.paused && cfg.view !== 'original' && !S.drm && !S.blocked) capture();
  }

  // ───────── 与弹窗通信 / 快捷键 ─────────
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg.type !== 'string') return;
    if (msg.type === 'ses:enable') {
      if (msg.on) enable(); else disable();
      sendResponse({ ok: true });
    } else if (msg.type === 'ses:status') {
      if (S.video) {
        sendResponse(status());
      } else if (window === window.top) {
        // 顶层页面稍等一下再回应, 让真正挂着视频的 iframe 先回(先到先得)
        setTimeout(() => sendResponse(status()), 80);
        return true;
      }
    }
  });

  window.addEventListener('keydown', (e) => {
    if (!S.enabled || !S.video || !e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    let next = null;
    if (e.code === 'KeyZ') next = cfg.view === 'original' ? 'enhanced' : 'original'; // 与原画对比
    else if (e.code === 'KeyX') next = cfg.view === 'noise' ? 'enhanced' : 'noise'; // 查看画面噪声图
    if (!next) return;
    e.preventDefault();
    cfg.view = next;
    chrome.storage.local.set({ view: next });
  }, true);

  window.addEventListener('resize', syncBox);
  document.addEventListener('fullscreenchange', syncBox);
})();
