// Opens demo/index.html from disk in headless Chrome, drives the 3-tab lab with real mouse and key events, and checks UX, layout shift, responsiveness, accessibility, and offline integrity.
// usage: node demo/check_page.mjs [screenshot folder]      environment: CHROME (default google-chrome). Needs node 22 or newer.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const work = process.env.DEMO_WORK || path.join(here, '.check_work');
const shots = process.argv[2] || path.join(work, 'shots');
const profile = path.join(work, 'c' + process.pid);
const baseUrl = pathToFileURL(path.join(here, 'index.html')).href;
fs.mkdirSync(shots, { recursive: true });
fs.mkdirSync(profile, { recursive: true });

const chrome = spawn('nice', [
  '-n', '5', process.env.CHROME || 'google-chrome',
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-component-update', '--disable-sync',
  '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'
], { stdio: 'ignore', env: { ...process.env, TMPDIR: profile } });

const wait = ms => new Promise(r => setTimeout(r, ms));
let port;
for (let i = 0; i < 150 && !port; i++) {
  await wait(100);
  try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
}
if (!port) { chrome.kill(); throw Error('Chrome did not start'); }

const target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page');
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));

let id = 0;
const open = new Map(), errors = [], requests = [];
ws.addEventListener('message', m => {
  const d = JSON.parse(m.data);
  if (d.id) {
    const [ok, no] = open.get(d.id);
    open.delete(d.id);
    d.error ? no(Error(d.error.message)) : ok(d.result);
  } else if (d.method === 'Runtime.exceptionThrown') {
    errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
  } else if (d.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'assert'].includes(d.params.type)) {
    errors.push(d.params.args.map(a => a.value).join(' '));
  } else if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error') {
    errors.push(d.params.entry.text);
  } else if (d.method === 'Network.requestWillBeSent') {
    requests.push(d.params.request.url);
  }
});

const cdp = (method, params = {}) => new Promise((ok, no) => { open.set(++id, [ok, no]); ws.send(JSON.stringify({ id, method, params })); });
const js = async e => {
  const r = await cdp('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};

const results = [], ok = (name, pass, info = '') => { results.push(pass); console.log(`${pass ? 'ok  ' : 'FAIL'} ${name}${info ? ': ' + info : ''}`); };
for (const d of ['Page', 'Runtime', 'Log', 'Network', 'Accessibility']) await cdp(d + '.enable');

const load = async (w, h, scheme, mobile = false, hash = '') => {
  await cdp('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: mobile ? 2 : 1, mobile });
  await cdp('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: scheme }] });
  await cdp('Page.navigate', { url: 'about:blank' });
  await wait(50);
  await cdp('Page.navigate', { url: baseUrl + hash });
  for (let i = 0; i < 200; i++) {
    await wait(50);
    if (await js('document.documentElement.dataset.ready === "1"').catch(() => 0)) break;
  }
  await js(`window.__cls = 0, window.__n = 0, new PerformanceObserver(l => { for (const e of l.getEntries()) { __cls += e.value; __n++; (window.__src ??= []).push([e.value, ...e.sources.map(s => (s.node?.id || s.node?.className?.baseVal || s.node?.className || s.node?.nodeName) + ' ' + JSON.stringify([s.previousRect, s.currentRect].map(r => [r.x, r.y, r.width, r.height].map(Math.round))))]); } }).observe({ type: "layout-shift" }), 1`);
  await wait(160);
};

const shot = async (name, sel) => {
  let clip;
  if (sel) {
    clip = await js(`(() => { const b = document.querySelector('${sel}').getBoundingClientRect(); return { x: 0, y: Math.max(0, b.top + scrollY - 10), width: innerWidth, height: b.height + 20, scale: 1 }; })()`);
  } else {
    clip = await js('({ x: 0, y: 0, width: innerWidth, height: Math.max(innerHeight, document.documentElement.scrollHeight), scale: 1 })');
  }
  const r = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip });
  fs.writeFileSync(path.join(shots, name + '.png'), Buffer.from(r.data, 'base64'));
};

const text = s => js(`document.querySelector('${s}').textContent`);
const see = s => js(`document.querySelector('${s}').scrollIntoView({ block: 'center', behavior: 'instant' })`);
let slipped = 0, drags = 0;

async function drag(sel, from, to, steps = 24) {
  await see(sel);
  await wait(60);
  const cls0 = await js('__cls');
  const b = await js(`(() => { const e = document.querySelector('${sel}'), b = e.getBoundingClientRect(); return { x: b.left + 9, w: b.width - 18, y: b.top + b.height / 2 }; })()`);
  const at = f => ({ x: b.x + b.w * f, y: b.y });
  const cur = from ?? await js(`(() => { const e = document.querySelector('${sel}'); return (e.value - e.min) / (e.max - e.min); })()`);
  await cdp('Input.dispatchMouseEvent', { type: 'mousePressed', button: 'left', clickCount: 1, ...at(cur) });
  for (let i = 1; i <= steps; i++) {
    await cdp('Input.dispatchMouseEvent', { type: 'mouseMoved', button: 'left', buttons: 1, ...at(cur + (to - cur) * i / steps) });
  }
  await cdp('Input.dispatchMouseEvent', { type: 'mouseReleased', button: 'left', clickCount: 1, ...at(to) });
  await wait(100);
  const d = await js('__cls') - cls0;
  slipped += d;
  drags++;
  if (d > 0 && process.env.DEBUG) console.log('shift', sel, d, await js('JSON.stringify(__src.slice(-2))'));
}

const click = async sel => {
  await see(sel);
  const b = await js(`(() => { const b = document.querySelector('${sel}').getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; })()`);
  for (const type of ['mousePressed', 'mouseReleased']) await cdp('Input.dispatchMouseEvent', { type, button: 'left', clickCount: 1, ...b });
  await wait(120);
};
const key = async (k, code) => {
  for (const type of ['keyDown', 'keyUp']) await cdp('Input.dispatchKeyEvent', { type, key: k, code: k, windowsVirtualKeyCode: code });
  await wait(70);
};
const checkAX = async label => {
  const ax = (await cdp('Accessibility.getFullAXTree')).nodes.filter(n => !n.ignored && ['button', 'slider', 'radio', 'switch', 'checkbox', 'link', 'image', 'img', 'tab'].includes(n.role?.value));
  ok(`accessibility (${label})`, ax.every(n => n.name?.value), `${ax.length} checked` + ax.filter(n => !n.name?.value).map(n => ' ' + n.role.value).join());
};

try {
  const t0 = Date.now();
  await load(1280, 900, 'light');
  ok('loads from file://', await js('document.documentElement.dataset.ready === "1"'), `${((Date.now() - t0) / 1e3).toFixed(1)} s`);

  // Tab navigation, keyboard arrows, URL hash sync
  const initTabs = await js(`({ sel: document.querySelector('.tab[aria-selected="true"]').dataset.tab, h1: document.querySelector('#panel-inputs').hidden, h2: document.querySelector('#panel-bar').hidden, h3: document.querySelector('#panel-stall').hidden })`);
  ok('tabs: starts on Tab 1 (#inputs)', initTabs.sel === 'inputs' && !initTabs.h1 && initTabs.h2 && initTabs.h3);

  // Verify toy does NOT tick while on Tab 1
  const uIdle0 = +(await text('#t-upd')).replace(/,/g, '');
  await wait(350);
  const uIdle1 = +(await text('#t-upd')).replace(/,/g, '');
  ok('tab 3 toy stays paused while inactive', uIdle0 === uIdle1 && uIdle1 === 1, `updates ${uIdle0} -> ${uIdle1}`);

  // Keyboard arrow nav across tablist
  await js(`document.querySelector('#tab-inputs').focus()`);
  await key('ArrowRight', 39);
  const afterR1 = await js(`[location.hash, document.querySelector('.tab[aria-selected="true"]').dataset.tab, document.querySelector('#plot2 svg').getAttribute('viewBox')]`);
  await key('ArrowRight', 39);
  const afterR2 = await js(`[location.hash, document.querySelector('.tab[aria-selected="true"]').dataset.tab, document.querySelector('#plot4 svg').getAttribute('viewBox')]`);
  await key('ArrowRight', 39);
  const afterWrap = await js(`[location.hash, document.querySelector('.tab[aria-selected="true"]').dataset.tab]`);
  await key('End', 35);
  const afterEnd = await js(`location.hash`);
  await key('Home', 36);
  const afterHome = await js(`location.hash`);
  ok('tabs: keyboard navigation & URL hash sync',
    afterR1[0] === '#bar' && afterR1[1] === 'bar' && / \d{3,} /.test(' ' + afterR1[2] + ' ') &&
    afterR2[0] === '#stall' && afterR2[1] === 'stall' && / \d{3,} /.test(' ' + afterR2[2] + ' ') &&
    afterWrap[0] === '#inputs' && afterEnd === '#stall' && afterHome === '#inputs',
    `plot2=${afterR1[2]} | plot4=${afterR2[2]}`);

  // Tab 1: What it listens to
  const moved = async sel => {
    await click('#reset1');
    await drag(sel, null, 1);
    const a = parseFloat(await text('#tv-net')), f = parseFloat(await text('#tv-rule'));
    await drag(sel, null, 0);
    const b = parseFloat(await text('#tv-net')), h = parseFloat(await text('#tv-rule'));
    return [Math.max(a, b), Math.max(f, h)];
  };
  const N = await js(`document.querySelectorAll('#states1 input').length`);
  for (let i = 0; i < N; i++) {
    await js(`document.querySelectorAll('#states1 input')[${i}].click()`);
    await wait(60);
    const name = await js(`document.querySelectorAll('#states1 .chip')[${i}].textContent`);
    const r = await moved('#ret'), c = await moved('#aq'), g = await moved('#g');
    ok(`tab 1, ${name}`, c[0] > 0.5 && g[0] > 0.5 && r[1] === 0, `net/formula TV: ret ${r[0]}%/${r[1]}%, Q ${c[0]}%/${c[1]}%, g ${g[0]}%/${g[1]}%`);
  }
  await js(`document.querySelectorAll('#states1 input')[1].click()`);
  await see('#ret');
  await js(`document.querySelector('#aq').focus()`);
  const k0 = await text('#tv-net');
  for (let i = 0; i < 12; i++) await key('ArrowRight', 39);
  ok('tab 1, arrow keys move slider and target', k0 !== await text('#tv-net'), `${k0} -> ${await text('#tv-net')}`);
  await click('#reset1');
  ok('tab 1, reset returns to logged state', (await text('#tv-net')) === '0.0%');
  await click('#acts label:nth-child(2) input');
  ok('tab 1, action selector switches target action', /action 2/.test(await text('label[for=aq]')), await text('label[for=aq]'));
  await js(`document.querySelectorAll('#acts input')[0].click()`);
  await click('#sliders1 .sweep');
  await wait(650);
  const mid = await text('output[for=ret]');
  await wait(3000);
  ok('tab 1, sweep button plays and returns', mid !== await text('output[for=ret]'), `${mid} mid-sweep, ${await text('output[for=ret]')} after`);
  const t1Takeaway = await text('#takeaway1');
  ok('tab 1, fleet takeaway populated from data.fleet', /7,543/.test(t1Takeaway) && /1\.0%/.test(t1Takeaway) && /45%/.test(t1Takeaway), t1Takeaway.slice(0, 90) + '...');

  // Tab 1 upgrade checks: inline reach meters + Auto-demo button
  await js(`document.querySelectorAll('#states1 input')[1].click()`);
  await wait(80);
  const reaches = await js(`[...document.querySelectorAll('#sliders1 .reach')].map(e => ({ r: +e.dataset.reach, txt: e.querySelector('.reach-val').textContent }))`);
  ok('tab 1, inline reach meters populated & ret < Q and g',
    reaches.length === 3 && reaches[0].r > 0 && reaches[0].r < reaches[1].r && reaches[0].r < reaches[2].r,
    reaches.map(x => x.txt).join(' / '));

  await click('#demo1');
  await wait(350);
  const demoMid = await js(`({ txt: document.querySelector('#demo1').textContent, playing: document.querySelector('#demo1').dataset.playing, active: document.querySelectorAll('#sliders1 .sl.demo-active').length, retVal: document.querySelector('output[for=ret]').textContent })`);
  await click('#demo1');
  await wait(120);
  const demoStopped = await js(`({ txt: document.querySelector('#demo1').textContent, playing: document.querySelector('#demo1').dataset.playing, active: document.querySelectorAll('#sliders1 .sl.demo-active').length })`);
  await click('#demo1');
  await wait(250);
  await drag('#g', null, 0.8);
  const demoAfterDrag = await js(`({ playing: document.querySelector('#demo1').dataset.playing, active: document.querySelectorAll('#sliders1 .sl.demo-active').length })`);
  await click('#reset1');
  ok('tab 1, Auto-demo starts, stops on click, and cancels on manual drag',
    /Stop demo/.test(demoMid.txt) && demoMid.playing === '1' && demoMid.active === 1 &&
    /Auto-demo/.test(demoStopped.txt) && demoStopped.playing === '0' && demoStopped.active === 0 &&
    demoAfterDrag.playing === '0' && demoAfterDrag.active === 0,
    `mid=${demoMid.txt} (${demoMid.retVal}), stop=${demoStopped.txt}`);

  await checkAX('tab 1');

  // Tab 2: The moving bar
  await click('#tab-bar');
  const p2Width = await js(`document.querySelector('#plot2 svg').getBoundingClientRect().width`);
  ok('tab 2, plot renders at full width on tab switch', p2Width > 600, `${Math.round(p2Width)} px`);
  const n2 = await js(`document.querySelectorAll('#states2 input').length`);
  for (let i = 0; i < n2; i++) {
    await js(`document.querySelectorAll('#states2 input')[${i}].click()`);
    await wait(90);
    const a = [await text('#bend'), await text('#klr')];
    const ghost0 = await js(`document.querySelector('#plot2 .ghost-bar').dataset.active`);
    await drag('#v', null, 0);
    const lo = +(await text('#bend'));
    const zLo = await js(`({ l: +document.querySelector('#plot2 .zone-crush').getAttribute('width'), r: +document.querySelector('#plot2 .zone-keep').getAttribute('width'), h: +document.querySelector('#p2-h').textContent, cols: document.querySelectorAll('#p2-bars .pcol').length })`);
    await drag('#v', null, 1);
    const hi = +(await text('#bend'));
    const ghostHi = await js(`({ active: document.querySelector('#plot2 .ghost-bar').dataset.active, gx: +document.querySelector('#plot2 .ghost-bar').getAttribute('x1'), bx: +document.querySelector('#plot2 .bar-line').getAttribute('x1'), lbl: document.querySelector('#plot2 .ghost-bar-lbl').textContent, vis: document.querySelector('#plot2 .ghost-bar-lbl').getAttribute('visibility') })`);
    const zHi = await js(`({ l: +document.querySelector('#plot2 .zone-crush').getAttribute('width'), r: +document.querySelector('#plot2 .zone-keep').getAttribute('width'), h: +document.querySelector('#p2-h').textContent, top: document.querySelector('#p2-top').textContent })`);
    await click('#reset2');
    const ghostReset = await js(`document.querySelector('#plot2 .ghost-bar').dataset.active`);
    await drag('#end', null, 0);
    const e = +(await text('#bend'));
    const dots = await js(`document.querySelectorAll('#plot2 .pt').length`);
    await click('#reset2');
    const chipName = await js(`document.querySelectorAll('#states2 .chip')[${i}].textContent`);
    ok(`tab 2, ${chipName}`, hi > lo && e > +a[0] && dots > 1 && zHi.l > zLo.l && zHi.r < zLo.r && zHi.h < zLo.h && zLo.cols === dots && ghost0 === '0' && ghostHi.active === '1' && ghostHi.vis === 'visible' && ghostHi.lbl === 'logged' && Math.abs(ghostHi.bx - ghostHi.gx) > 8 && ghostReset === '0',
      `bar ${lo}..${hi}, ghost ${ghost0}->${ghostHi.active}->${ghostReset}, zones L ${Math.round(zLo.l)}->${Math.round(zHi.l)}px, H ${zLo.h.toFixed(2)}->${zHi.h.toFixed(2)} (top ${zHi.top}); KL ${a[1]}; ${dots} cols`);
  }
  await click('#panel-bar details.formula summary');
  ok('tab 2, collapsed 4-line formula opens with constants', await js(`document.querySelector('#panel-bar details.formula').open`) && /k = 0\.6/.test(await text('#consts')));
  await click('#panel-bar details.formula summary');
  const t2Takeaway = await text('#takeaway2');
  ok('tab 2, slope takeaway populated from data.fleet.slopes', /1,813/.test(t2Takeaway) && /94%/.test(t2Takeaway) && /3\.1/.test(t2Takeaway), t2Takeaway);
  await checkAX('tab 2');

  const cost = await js(`(async () => { document.querySelectorAll('#states2 input')[1].click(); const real = requestAnimationFrame; await new Promise(r => real(() => real(r))); const e = document.querySelector('#v'), t = []; for (let i = 0; i < 30; i++) { let f; window.requestAnimationFrame = g => (f = g, 0); e.value = -0.6 + i * 0.1; e.dispatchEvent(new Event('input')); window.requestAnimationFrame = real; const a = performance.now(); f(); document.body.offsetHeight; t.push(performance.now() - a); await new Promise(r => real(r)); } t.sort((x, y) => x - y); return t[15].toFixed(1) + ' ms median, ' + t[29].toFixed(1) + ' ms worst'; })()`);
  console.log('     heaviest slider update (#v): ' + cost);

  // Tab 3: The early stall (live 5x5 gridworld)
  await click('#tab-stall');
  const p4Width = await js(`document.querySelector('#plot4 svg').getBoundingClientRect().width`);
  ok('tab 3, live plot renders at full width on tab switch', p4Width > 350, `${Math.round(p4Width)} px`);
  const ghostD0 = await js(`document.querySelector('#plot4 .ln.ghost-ref')?.getAttribute('d') || ''`);
  ok('tab 3, ghost No-PG reference path rendered immediately', /^M[\d.]+ [\d.]+L/.test(ghostD0), `${ghostD0.split('L').length} pts`);
  await click('#restart');
  const upd = async () => +(await text('#t-upd')).replace(/,/g, '');
  const until = async n => { for (let i = 0; i < 600 && await upd() < n; i++) await wait(50); };
  const goals = () => js(`(() => { const p = document.querySelector('#plot4 .ln.rule').getAttribute('d').split('L').pop().split(' '); const h = document.querySelector('#plot4').clientHeight; return +((h - 42 - p[1]) / (h - 42 - 24) * 50).toFixed(1); })()`);
  await until(450);
  const before = await goals(), u0 = await upd();
  await click('#pg');
  await until(u0 + 250);
  const after = await goals(), u1 = await upd();
  ok('tab 3, toy stalls then 1-line PG breaks deadlock', before < 8 && after > 20, `${before} goals/100 at upd ${u0} -> ${after} at upd ${u1}`);

  // Pause when switching away from Tab 3
  await click('#tab-inputs');
  const uAway0 = await upd();
  await wait(350);
  const uAway1 = await upd();
  ok('tab 3, animation stops when switching away', uAway0 === uAway1, `updates stayed at ${uAway0}`);

  await click('#tab-stall');
  await checkAX('tab 3');

  ok('zero layout shift during desktop drags', slipped < 1e-4, `CLS ${slipped.toFixed(6)} over ${drags} drags`);

  // Direct URL hash load check (#bar)
  await load(1280, 900, 'light', false, '#bar');
  ok('direct #bar URL hash opens Tab 2 cleanly', await js(`document.querySelector('.tab[aria-selected="true"]').dataset.tab === 'bar' && document.querySelector('#plot2 svg').getBoundingClientRect().width > 600`));

  // Theme toggle button check
  await load(1280, 900, 'light');
  await click('#theme');
  ok('theme toggle switches light/dark', (await js(`document.documentElement.dataset.theme`)) === 'dark');

  // Desktop screenshots (light & dark across all 3 tabs)
  for (const scheme of ['light', 'dark']) {
    await load(1280, 900, scheme);
    await js(`document.querySelectorAll('#states1 input')[1].click()`);
    await drag('#g', null, 0.85);
    await js('scrollTo(0, 0)');
    await wait(120);
    await shot(`tab1_${scheme}`);

    await click('#tab-bar');
    await js(`document.querySelectorAll('#states2 input')[0].click()`);
    await js('scrollTo(0, 0)');
    await wait(120);
    await shot(`tab2_${scheme}`);
    await wait(120);
    await drag('#v', null, 0.88);
    await js('scrollTo(0, 0)');
    await wait(120);
    await shot(`tab2_drag_${scheme}`);

    await click('#tab-stall');
    await click('#restart');
    await until(320);
    await click('#pg');
    await until(580);
    await click('#run'); // pause cleanly for crisp screenshot
    await js('scrollTo(0, 0)');
    await wait(120);
    await shot(`tab3_${scheme}`);
  }

  // Responsive checks: 360px, 390px, 820px across all 3 tabs
  const seen = [];
  for (const w of [360, 390, 820]) {
    await load(w, 844, 'light', w < 800);
    let maxOver = 0;
    for (const tab of ['inputs', 'bar', 'stall']) {
      await click('#tab-' + tab);
      await wait(80);
      maxOver = Math.max(maxOver, await js(`document.documentElement.scrollWidth - innerWidth`));
    }
    ok(`no horizontal overflow at ${w} px (all 3 tabs)`, maxOver <= 0, `${maxOver} px over`);

    if (w === 390) {
      await click('#tab-inputs');
      await js(`document.querySelectorAll('#states1 input')[1].click()`);
      await wait(80);
      const h0 = await js(`document.querySelector('#panel-inputs').getBoundingClientRect().height`);
      await drag('#g', null, 0.85);
      const h1 = await js(`document.querySelector('#panel-inputs').getBoundingClientRect().height`);
      ok('phone (390px): panel height & CLS stable while dragging', Math.abs(h0 - h1) < 1 && slipped < 1e-4, `dH=${(h1 - h0).toFixed(1)}px, CLS=${slipped.toFixed(6)}`);

      for (const n of [1, 6]) {
        await js(`document.querySelectorAll('#states1 input')[${n}].click()`);
        await wait(80);
        for (const s of ['#ret', '#aq', '#g']) {
          await drag(s, null, 0.8);
          const v = await js(`(() => { const w = document.querySelector('.watch').getBoundingClientRect(), s = document.querySelector('${s}').getBoundingClientRect(); return [w.top, w.bottom, s.top, s.bottom].map(Math.round); })()`);
          seen.push(v[0] >= -1 && v[1] <= v[2] && v[3] <= 844);
        }
        const r = await cdp('Page.captureScreenshot', { format: 'png' });
        fs.writeFileSync(path.join(shots, `phone_drag_${n}.png`), Buffer.from(r.data, 'base64'));
      }
      ok('phone (390px): sticky bars + slider visible together during drag', seen.every(Boolean), `${seen.filter(Boolean).length} of ${seen.length}`);

      await js(`document.querySelectorAll('#states1 input')[1].click()`);
      await drag('#g', null, 0.85);
      await js('scrollTo(0, 0)');
      await shot('phone_tab1_light');

      await click('#tab-bar');
      await js('scrollTo(0, 0)');
      await wait(100);
      await shot('phone_tab2_light');

      await click('#tab-stall');
      await click('#restart');
      await until(280);
      await click('#pg');
      await until(480);
      await click('#run');
      await js('scrollTo(0, 0)');
      await wait(100);
      await shot('phone_tab3_light');
    }
  }

  await load(390, 844, 'dark', true);
  await drag('#g', null, 0.85);
  await js('scrollTo(0, 0)');
  await shot('phone_tab1_dark');

  ok('no console errors or warnings', !errors.length, errors.join(' | '));
  const web = requests.filter(r => !/^(file|data|blob|about):/.test(r));
  ok('no network requests', !web.length, web.join(' ') || `${new Set(requests).size} file opened`);
} finally {
  ws.close();
  chrome.kill();
  fs.rmSync(profile, { recursive: true, force: true });
}

console.log(results.every(Boolean) ? `\nall ${results.length} checks passed; screenshots in ${shots}` : '\nSOME CHECKS FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
