// Stream Enhancer: 弹窗
const DEFAULTS = {
  serverUrl: 'ws://127.0.0.1:8765',
  token: '',
  denoise: 50,
  enhance: true,
  view: 'enhanced',
  maxH: 540,
};
const $ = (id) => document.getElementById(id);
const set = (patch) => chrome.storage.local.set(patch);
const DASH = '–';

let tabId = null;
let firstPoll = true;

async function send(msg) {
  if (tabId == null) return null;
  try {
    return await chrome.tabs.sendMessage(tabId, msg);
  } catch (e) {
    return null; // 页面没有注入内容脚本(系统页面, 或扩展安装前就已打开的标签页)
  }
}

function setDot(state) {
  const dot = $('dot');
  if (dot) dot.className = 'dot ' + state;
}

function isLocalServer(value) {
  try {
    const host = new URL(value).hostname.replace(/^\[|\]$/g, '').toLowerCase();
    return host === '127.0.0.1' || host === 'localhost' || host === '::1';
  } catch (e) {
    return false;
  }
}

function updatePrivacyWarn() {
  const warn = $('privacyWarn');
  if (!warn) return;
  warn.hidden = isLocalServer($('serverUrl').value.trim() || DEFAULTS.serverUrl);
}

function showStatus(st) {
  if (!st) {
    setDot('off');
    for (const id of ['conn', 'lat', 'serverMs', 'fps', 'out', 'model', 'sigma']) {
      $(id).textContent = DASH;
    }
    $('msg').textContent = tabId == null
      ? '无法访问当前标签页。'
      : '这个页面用不了。普通网页的话，刷新一次再打开弹窗。';
    $('enhance').disabled = true;
    $('enhanceNote').textContent = '当前页面不可用。';
    $('enhanceNote').classList.remove('warn');
    return;
  }

  let state = 'off';
  let connText = '已关闭';
  if (st.enabled) {
    if (st.connected) {
      state = 'ok';
      connText = '已连接';
    } else if (st.attached) {
      if (st.msg && /令牌|地址|连不上|失败|错误|服务端/.test(st.msg)) {
        state = 'err';
        connText = '连接失败';
      } else {
        state = 'wait';
        connText = '正在连接服务…';
      }
    } else {
      state = 'wait';
      connText = '等待视频…';
    }
  }
  setDot(state);
  $('conn').textContent = connText;

  $('lat').textContent = st.connected && st.latency ? st.latency + ' ms' : DASH;
  $('serverMs').textContent = st.connected && st.serverMs ? st.serverMs + ' ms' : DASH;
  $('fps').textContent = st.connected && st.fps ? String(st.fps) : DASH;
  $('out').textContent = st.out || DASH;
  $('sigma').textContent = typeof st.sigma === 'number' ? st.sigma.toFixed(2) : DASH;

  const info = st.info;
  let modelText = DASH;
  if (st.connected && info) {
    const bits = [];
    if (info.enhance_model) {
      bits.push((Number(info.scale) > 1 ? info.scale + '× ' : '') + '增强');
    } else {
      bits.push('无增强模型');
    }
    bits.push(info.denoise_model ? '降噪模型' : '经典降噪');
    modelText = bits.join(' · ');
  }
  $('model').textContent = modelText;

  const hasModel = !!(st.connected && info && info.enhance_model);
  $('enhance').disabled = !hasModel;
  let note = '';
  let noteWarn = false;
  if (!st.enabled) {
    note = '打开开关后生效。';
  } else if (!st.attached) {
    note = '开始播放视频后会自动接入。';
  } else if (!st.connected) {
    note = '正在连接本地服务…';
  } else if (!hasModel) {
    note = '服务端没有加载增强模型，目前只做降噪。启动服务时加 --enhance-model。';
    noteWarn = true;
  }
  $('enhanceNote').textContent = note;
  $('enhanceNote').classList.toggle('warn', noteWarn);

  $('msg').textContent = st.msg || (st.enabled && !st.attached ? '开始播放视频后会自动接入。' : '');
}

async function poll() {
  const st = await send({ type: 'ses:status' });
  if (st && firstPoll) {
    $('on').checked = !!st.enabled;
    firstPoll = false;
  }
  showStatus(st);
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  tabId = tab ? tab.id : null;

  const c = await chrome.storage.local.get(DEFAULTS);
  $('serverUrl').value = c.serverUrl;
  $('token').value = c.token;
  $('denoise').value = c.denoise;
  $('denoiseVal').textContent = c.denoise + '%';
  $('enhance').checked = !!c.enhance;
  $('enhance').disabled = true;
  $('maxH').value = String(c.maxH);
  const r = document.querySelector('input[name="view"][value="' + c.view + '"]');
  if (r) r.checked = true;

  // 首次使用/没有令牌时，直接把连接设置展开并聚焦令牌，避免用户找不到入口
  if (!c.token) {
    $('connDetails').open = true;
    $('token').focus();
  }
  updatePrivacyWarn();

  $('on').addEventListener('change', () => {
    if ($('on').checked && !$('token').value.trim()) {
      $('connDetails').open = true;
      $('token').focus();
    }
    send({ type: 'ses:enable', on: $('on').checked });
  });

  for (const radio of document.querySelectorAll('input[name="view"]')) {
    radio.addEventListener('change', () => set({ view: radio.value }));
  }

  $('denoise').addEventListener('input', () => {
    $('denoiseVal').textContent = $('denoise').value + '%';
  });
  $('denoise').addEventListener('change', () => {
    set({ denoise: Number($('denoise').value) });
  });
  $('enhance').addEventListener('change', () => {
    set({ enhance: $('enhance').checked });
  });
  $('maxH').addEventListener('change', () => {
    set({ maxH: Number($('maxH').value) });
  });
  $('serverUrl').addEventListener('change', () => {
    $('serverUrl').value = $('serverUrl').value.trim() || DEFAULTS.serverUrl;
    set({ serverUrl: $('serverUrl').value });
    updatePrivacyWarn();
  });
  $('token').addEventListener('change', () => {
    $('token').value = $('token').value.trim();
    set({ token: $('token').value });
  });

  // 外部(快捷键/开启时自动切换)改了视图时, 弹窗里的选中项跟着变
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'local' && changes.view) {
      const el = document.querySelector('input[name="view"][value="' + changes.view.newValue + '"]');
      if (el) el.checked = true;
    }
  });

  poll();
  setInterval(poll, 600);
}

init();
