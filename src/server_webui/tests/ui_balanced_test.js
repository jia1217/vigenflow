// Drive the served page in headless Chrome: no memory-mode selector, and generation posts no mode.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const WebSocket = require('/usr/share/nodejs/ws');
const [base, profile, shot] = process.argv.slice(2);
const delay = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const chrome = spawn('google-chrome', ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run',
    '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--window-size=1000,2400', base], { stdio: 'ignore' });
  try {
    const portFile = path.join(profile, 'DevToolsActivePort');
    while (!fs.existsSync(portFile)) await delay(100);
    const [port] = fs.readFileSync(portFile, 'utf8').trim().split('\n');
    let page;
    for (let i = 0; !page && i < 50; i++) {
      page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page' && t.url.startsWith(base));
      if (!page) await delay(100);
    }
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.once('open', res); ws.once('error', rej); });
    let id = 0; const pending = new Map();
    ws.on('message', raw => { const m = JSON.parse(raw); if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
    const send = (method, params = {}) => new Promise(res => { pending.set(++id, res); ws.send(JSON.stringify({ id, method, params })); });
    const run = async expr => {
      const m = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
      if (m.result.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails));
      return m.result.result.value;
    };
    const waitFor = async (expr, ms) => { for (const end = Date.now() + ms; Date.now() < end; await delay(250)) if (await run(expr)) return; throw new Error('timeout: ' + expr); };

    await waitFor(`document.getElementById('controls')?.disabled === false`, 15000);
    const models = await (await fetch(base + 'v1/models')).json();
    // An edit model is listed as one entry with its generation model, so only the page's own entries can be selected.
    const listed = await run(`[...document.getElementById('model').options].map(o => o.value)`);
    const missing = models.data.map(m => m.id).filter(id => !listed.includes(id));
    if (missing.some(id => !id.endsWith('-edit'))) throw new Error('Models missing from the page: ' + missing);
    for (const model of models.data.filter(m => listed.includes(m.id))) {
      await run(`(() => {
        const $ = id => document.getElementById(id);
        $('model').value = ${JSON.stringify(model.id)};
        $('model').dispatchEvent(new Event('change'));
        $('advanced-settings').open = true;
        if ($('video-length').hidden === Boolean(${model.video === true})) throw new Error('Video duration visibility');
        if ($('keep-denoising-field').hidden === Boolean(${model.keep_denoising === true})) throw new Error('Denoiser control visibility');
        if ($('mode') || $('mode-field')) throw new Error('Memory mode selector still present');
        if (/memory mode|performance/i.test($('advanced-settings').innerText)) throw new Error('Mode text still shown');
      })()`);
    }
    console.log('PASS: no memory mode selector for any of', listed.length, 'models; listed with their generation model:', missing.join(', '));
    await run(`(() => {
      const $ = id => document.getElementById(id);
      $('model').value = 'ltx-video-2B'; $('model').dispatchEvent(new Event('change'));
      $('prompt').value = 'Falling snow';
      $('video-seconds').value = '0.4'; $('frame-rate').value = '24';
      $('frame-rate').dispatchEvent(new Event('change'));
      if (!$('video-length-help').textContent.startsWith('9 frames')) throw new Error('Wrong frame count');
      $('generate').click();
    })()`);
    await waitFor(`!document.getElementById('controls').disabled`, 15000);
    await run(`(() => {
      const $ = id => document.getElementById(id);
      if ($('output-video').hidden || !$('download').download.endsWith('.mp4')) throw new Error($('status').textContent);
    })()`);
    console.log('PASS: LTX video controls, MP4 preview and download');
    await run(`(() => {
      const $ = id => document.getElementById(id);
      $('model').value = 'minimax-h3'; $('model').dispatchEvent(new Event('change'));
      if ($('video-audio').hidden) throw new Error('Sound and Music hidden for MiniMax-H3');
      if ($('frame-rate').value !== '24' || !$('frame-rate').disabled) throw new Error('MiniMax-H3 frame rate');
      if (!$('video-length-help').textContent.includes('124 frames')) throw new Error($('video-length-help').textContent);
      if ($('input-field').hidden || $('ref-heading').textContent !== 'First frame (optional)') throw new Error('first frame control');
      $('model').value = 'ltx-video-2B'; $('model').dispatchEvent(new Event('change'));
      if (!$('video-audio').hidden) throw new Error('LTX should not show Sound and Music');
      if ($('input-field').hidden) throw new Error('LTX first frame hidden');
    })()`);
    console.log('PASS: MiniMax-H3 sound, length and first frame; LTX first frame');
    // Wan2.2: a wide start image, uploaded and sent with a size that has its shape
    await run(`(async () => {
      const $ = id => document.getElementById(id);
      $('model').value = 'wan2.2-5B'; $('model').dispatchEvent(new Event('change'));
      if (!$('video-audio').hidden) throw new Error('Wan2.2 should not show Sound and Music');
      if ($('input-field').hidden || $('ref-heading').textContent !== 'First frame (optional)') throw new Error('Wan2.2 first frame control');
      const canvas = document.createElement('canvas'); canvas.width = 1000; canvas.height = 600;
      canvas.getContext('2d').fillRect(0, 0, 500, 600);
      const files = new DataTransfer();
      files.items.add(new File([await new Promise(done => canvas.toBlob(done))], 'start.png', { type: 'image/png' }));
      const input = document.querySelector('#input-field input[type=file]');
      input.files = files.files; input.dispatchEvent(new Event('change', { bubbles: true }));
      window.sentVideos = []; const plain = window.fetch;
      window.fetch = (url, options) => { if (String(url).includes('videos/generations')) window.sentVideos.push(JSON.parse(options.body)); return plain(url, options); };
    })()`);
    await waitFor(`Number(document.getElementById('width').value) > Number(document.getElementById('height').value) * 1.5 && !document.getElementById('controls').disabled`, 10000);
    await run(`(() => {
      const $ = id => document.getElementById(id);
      $('prompt').value = 'The fox walks'; $('video-seconds').value = '2'; $('video-seconds').dispatchEvent(new Event('input'));
      $('generate').click();
    })()`);
    await waitFor(`window.sentVideos.length === 1 && !document.getElementById('controls').disabled`, 15000);
    const wan = await run(`(() => {
      const $ = id => document.getElementById(id);
      if ($('output-video').hidden) throw new Error($('status').textContent);
      const { image, ...rest } = window.sentVideos[0];
      return { ...rest, image: String(image).slice(0, 22) };
    })()`);
    const [wanWidth, wanHeight] = wan.size.split('x').map(Number);
    if (wan.keep_denoising !== true) throw new Error('The kept worker is the default: ' + JSON.stringify(wan));
    if (wan.model !== 'wan2.2-5B' || !wan.image.startsWith('data:image/') || wanWidth % 32 || wanHeight % 32 ||
        Math.min(wanWidth, wanHeight) < 448 || Math.max(wanWidth, wanHeight) > 1280) throw new Error(JSON.stringify(wan));
    console.log('PASS: Wan2.2 first frame', JSON.stringify(wan));
    // Wan2.2: an image whose starting size (1152 x 800) is too large for the default 121 frames
    await run(`(async () => {
      const $ = id => document.getElementById(id);
      $('model').value = 'ltx-video-2B'; $('model').dispatchEvent(new Event('change'));
      $('model').value = 'wan2.2-5B'; $('model').dispatchEvent(new Event('change'));
      const canvas = document.createElement('canvas'); canvas.width = 1152; canvas.height = 800;
      canvas.getContext('2d').fillRect(0, 0, 500, 600);
      const files = new DataTransfer();
      files.items.add(new File([await new Promise(done => canvas.toBlob(done))], 'large.png', { type: 'image/png' }));
      const input = document.querySelector('#input-field input[type=file]');
      input.files = files.files; input.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitFor(`document.getElementById('width').value === '1152' && document.getElementById('height').value === '800' &&
                   document.getElementById('video-length-help').textContent.includes('1152 × 800') && !document.getElementById('controls').disabled`, 10000);
    await run(`(() => {
      const $ = id => document.getElementById(id), help = () => $('video-length-help').textContent;
      if ($('video-seconds').value !== '4.88') throw new Error('Length at 1152 x 800: ' + $('video-seconds').value);
      if (help() !== '117 frames = 4.88 s (frames are 4k + 1). At most 4.88 s at 1152 × 800.') throw new Error(help());
      $('keep-denoising').checked = false;
      $('generate').click();
    })()`);
    await waitFor(`window.sentVideos.length === 2 && !document.getElementById('controls').disabled`, 15000);
    const large = await run(`(() => {
      const $ = id => document.getElementById(id), help = () => $('video-length-help').textContent;
      if ($('output-video').hidden) throw new Error($('status').textContent);
      if (window.sentVideos[1].keep_denoising !== false) throw new Error('Keep denoising off was not sent');
      $('keep-denoising').checked = true;
      const seconds = $('video-seconds'), wait = () => new Promise(done => setTimeout(done, 50));
      const check = (value, frames, end) => {
        if (seconds.value !== value || !help().startsWith(frames + ' frames') || !help().endsWith(end)) throw new Error(value + ': ' + seconds.value + ' / ' + help());
      };
      const type = value => { seconds.value = value; seconds.dispatchEvent(new Event('input')); };
      const resize = async (width, height) => {
        for (const [id, side] of [['size', 'custom'], ['width', width], ['height', height]]) $(id).value = side;
        $('size').dispatchEvent(new Event('change')); await wait();
        $('width').value = width; $('height').value = height; updateLength(); await wait();
      };
      const updateLength = () => seconds.dispatchEvent(new Event('change'));
      const small = 'At most 5.04 s.', big = 'At most 4.88 s at 1152 × 800.';
      return (async () => {
        await resize(1120, 800); check('5.04', 121, small);    // the default comes back
        await resize(1152, 800); check('4.88', 117, big);
        type('4'); check('4', 97, big);                        // a shorter length stays, at every size
        updateLength(); check('4', 97, big);
        await resize(1120, 800); check('4', 97, small);
        await resize(1152, 800); type('5.04');                 // typing is not interrupted; leaving the box fits it
        check('5.04', 117, 'Shortened: this is the longest at 1152 × 800.');
        updateLength(); check('4.88', 117, big);
        const { image, ...rest } = window.sentVideos[1];
        return rest;
      })();
    })()`);
    if (large.size !== '1152x800' || large.seconds !== 4.88) throw new Error(JSON.stringify(large));
    console.log('PASS: Wan2.2 length limit at a large size', JSON.stringify(large));
    await run(`(() => {
      const $ = id => document.getElementById(id);
      $('model').value = 'flux1-schnell'; $('model').dispatchEvent(new Event('change'));
      $('size').value = 'custom'; $('size').dispatchEvent(new Event('change'));
      $('width').value = $('height').value = '512';
      $('prompt').value = 'A red fox in fresh snow'; $('seed').value = '0';
      window.sent = [];
      const real = window.fetch;
      window.fetch = async (url, init) => {
        if (init && init.method === 'POST') window.sent.push(JSON.parse(init.body));
        return real(url, init);
      };
      $('generate').click();
    })()`);
    await waitFor(`!document.getElementById('controls').disabled`, 60000);
    const status = await run(`document.getElementById('status').textContent`);
    if (!status.startsWith('Done')) throw new Error(status);
    const sent = await run('window.sent');
    if (sent.length !== 1 || 'mode' in sent[0]) throw new Error('Unexpected request: ' + JSON.stringify(sent));
    const details = await run(`document.body.innerText`);
    if (/memory mode/i.test(details)) throw new Error('Memory mode still shown in details');
    console.log('PASS:', status, 'request:', JSON.stringify(sent[0]));
    const png = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
    fs.writeFileSync(shot, Buffer.from(png.result.data, 'base64'));
    ws.close();
  } finally {
    chrome.kill();
  }
})().catch(e => { console.error(e); process.exit(1); });
