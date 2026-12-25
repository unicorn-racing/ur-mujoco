// The page of replay.py, live.py and drive.py. Z is up, units are metres, as in the simulator.
import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';

const $ = id => document.getElementById(id);
const COLORS = ['#f59e0b', '#38bdf8', '#f472b6', '#4ade80', '#a78bfa', '#f87171', '#2dd4bf', '#e2e8f0'];
const TRAIL = 60;                       // points of the short trail (3 s at 20 Hz)

// ---------------------------------------------------------------- loading
function unpack(buffer) {               // see common.pack
  const n = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
  const types = { float32: Float32Array, uint32: Uint32Array };
  header.data = {};
  for (const [name, type, shape, offset] of header.arrays)
    header.data[name] = new types[type](buffer, 4 + n + offset, shape.reduce((a, b) => a * b, 1));
  return header;
}
const load = async url => unpack(await (await fetch(url)).arrayBuffer());

const config = await (await fetch('config.json')).json();
const mode = config.mode;               // replay, live, drive
const world = await load('scene.bin');

// ---------------------------------------------------------------- 3D scene
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#8fb4d4');
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 500);
camera.up.set(0, 0, 1);
scene.add(new THREE.HemisphereLight('#ffffff', '#55565a', 1.9));
const sun = new THREE.DirectionalLight('#ffffff', 1.6);
sun.position.set(5, -5, 10);
scene.add(sun);

function geometry(name) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(world.data[name + '.v'], 3));
  if (world.data[name + '.uv']) g.setAttribute('uv', new THREE.BufferAttribute(world.data[name + '.uv'], 2));
  g.setIndex(new THREE.BufferAttribute(world.data[name + '.f'], 1));
  return g;
}
const deck = new THREE.TextureLoader().load('deck.png');
deck.colorSpace = THREE.SRGBColorSpace;
deck.wrapS = deck.wrapT = THREE.RepeatWrapping;
deck.anisotropy = renderer.capabilities.getMaxAnisotropy();
const bounds = new THREE.Box3();
for (const name of world.meshes) {
  const g = geometry(name);
  let material;
  if (name === 'road_top') {
    g.computeVertexNormals();
    material = new THREE.MeshLambertMaterial({ map: deck, side: THREE.DoubleSide });
    g.computeBoundingBox();
    bounds.copy(g.boundingBox);
  } else if (name === 'sides') {
    material = new THREE.MeshPhongMaterial({ color: '#b89e7a', flatShading: true, side: THREE.DoubleSide, shininess: 0 });
  } else {                              // walls: see-through, so that the car stays visible behind them
    material = new THREE.MeshPhongMaterial({ color: '#e6ebf0', flatShading: true, side: THREE.DoubleSide, shininess: 0, transparent: true, opacity: 0.6 });
  }
  scene.add(new THREE.Mesh(g, material));
}
const ground = new THREE.Mesh(new THREE.PlaneGeometry(120, 120), new THREE.MeshLambertMaterial({ color: '#8d8e86' }));
ground.position.z = -0.01;
scene.add(ground, new THREE.GridHelper(120, 120, '#7c7d76', '#7c7d76').rotateX(Math.PI / 2).translateY(-0.006));

const center = bounds.getCenter(new THREE.Vector3());
const size = bounds.getSize(new THREE.Vector3());
const controls = new OrbitControls(camera, renderer.domElement);
controls.listenToKeyEvents = () => {};

const partGeometry = world.parts.map(p => geometry(p.name));
const ringGeometry = new THREE.RingGeometry(0.8, 1, 32);
const Z = new THREE.Vector3(0, 0, 1), Y = new THREE.Vector3(0, 1, 0);

function makeCar(color, ghost) {
  const group = new THREE.Group(), wheels = [];
  world.hubs.forEach(h => {
    const w = new THREE.Group();
    w.position.fromArray(h);
    wheels.push(w);
    group.add(w);
  });
  world.parts.forEach((p, i) => {
    const gold = p.name.includes('gold');
    const rgb = gold ? new THREE.Color(color) : new THREE.Color().setRGB(...p.rgb, THREE.SRGBColorSpace);
    const material = new THREE.MeshPhongMaterial({ color: rgb, flatShading: true, side: THREE.DoubleSide, transparent: ghost, opacity: ghost ? 0.55 : 1, shininess: 40 });
    const mesh = new THREE.Mesh(partGeometry[i], material);
    if (p.wheel >= 0) {
      mesh.position.fromArray(world.hubs[p.wheel]).negate();
      wheels[p.wheel].add(mesh);
    } else group.add(mesh);
  });
  // a ring around the car so that it can be found from far away
  const ring = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, depthTest: false, transparent: true, opacity: 0.9 }));
  ring.position.set(0.16, 0, 0.02);
  ring.renderOrder = 2;
  group.add(ring);
  scene.add(group);
  return { group, wheels, ring };
}

function makeTrail(color, points) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(points * 3), 3));
  const line = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color }));
  line.frustumCulled = false;
  scene.add(line);
  return line;
}

// samples: [{p:[x,y,z]}] in time order. Jumps (car put back on the road) are not connected.
function drawTrail(line, count, point) {
  const a = line.geometry.attributes.position;
  let n = 0, last = null;
  for (let i = 0; i < count && n + 2 <= a.count; i++) {
    const p = point(i);
    if (last && Math.hypot(p[0] - last[0], p[1] - last[1]) < 0.4) {
      a.setXYZ(n++, last[0], last[1], last[2] + 0.03);
      a.setXYZ(n++, p[0], p[1], p[2] + 0.03);
    }
    last = p;
  }
  line.geometry.setDrawRange(0, n);
  a.needsUpdate = true;
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), qs = new THREE.Quaternion();
// pose of a car between two samples {q:[x y z qw qx qy qz], vis:[steer L R, travel x4, spin x4]}
function place(car, a, b, f) {
  if (Math.hypot(b.q[0] - a.q[0], b.q[1] - a.q[1]) > 0.4) f = f < 1 ? 0 : 1;      // jumped: do not glide across
  const mix = (x, y) => x + (y - x) * f;
  car.group.position.set(mix(a.q[0], b.q[0]), mix(a.q[1], b.q[1]), mix(a.q[2], b.q[2]));
  qa.set(a.q[4], a.q[5], a.q[6], a.q[3]);
  qb.set(b.q[4], b.q[5], b.q[6], b.q[3]);
  car.group.quaternion.slerpQuaternions(qa, qb, f);
  car.wheels.forEach((w, i) => {
    const steer = i < 2 ? mix(a.vis[i], b.vis[i]) : 0;
    w.position.z = world.hubs[i][2] + mix(a.vis[2 + i], b.vis[2 + i]);
    w.quaternion.setFromAxisAngle(Z, steer).multiply(qs.setFromAxisAngle(Y, mix(a.vis[6 + i], b.vis[6 + i])));
  });
}

// ---------------------------------------------------------------- cars
const cars = [];        // {name, color, visible, car (3D), trail, ...data}
let focus = 0;

function addCar(name, color, ghost, extra) {
  const c = { name, color, visible: true, model: makeCar(color, ghost), trail: makeTrail(color, 4000), ...extra };
  cars.push(c);
  return c;
}

function buildSelector() {
  $('carselect').innerHTML = '';
  $('legend').innerHTML = '';
  cars.forEach((c, i) => {
    if (!c.visible) return;
    $('carselect').add(new Option(c.name, i));
    const row = document.createElement('div');
    row.innerHTML = `<span class="dot" style="background:${c.color}"></span>`;
    row.append(c.name);
    row.title = c.name;
    row.onclick = () => setFocus(i);
    row.dataset.car = i;
    $('legend').append(row);
  });
  if (!cars[focus]?.visible) focus = cars.findIndex(c => c.visible);
  setFocus(focus);
}
function setFocus(i) {
  focus = i;
  $('carselect').value = i;
  for (const row of $('legend').children) row.classList.toggle('focus', +row.dataset.car === i);
  plotDirty = true;
  tableKey = '';
}
$('carselect').onchange = e => { setFocus(+e.target.value); e.target.blur(); };

// ---------------------------------------------------------------- camera
let cameraMode = 'orbit', snap = true;
function setCamera(name) {
  cameraMode = name;
  snap = true;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('on', b.dataset.cam === name));
  controls.enabled = name !== 'chase';
  controls.enableRotate = name === 'orbit';
  const half = Math.tan(camera.fov * Math.PI / 360);
  // distance that shows the whole track
  const dist = Math.max(size.y / 2 / half, size.x / 2 / half / camera.aspect);
  controls.target.copy(center);
  if (name === 'orbit') camera.position.set(center.x, center.y - dist * 0.8, center.z + dist * 0.85);
  if (name === 'top') camera.position.set(center.x, center.y - 0.01, center.z + dist * 1.15);
  controls.update();
}
document.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => { setCamera(b.dataset.cam); b.blur(); });
const cycleCamera = () => setCamera({ orbit: 'chase', chase: 'top', top: 'orbit' }[cameraMode]);
const forward = new THREE.Vector3(), wanted = new THREE.Vector3(), look = new THREE.Vector3();
// is there a deck over the car or between the car and the normal chase position? (world.data.line = road centre points)
function bridgeAbove(p, ahead) {
  const line = world.data.line;
  for (let back = 0; back <= 1.6; back += 0.4) {
    const x = p.x - ahead.x * back, y = p.y - ahead.y * back;
    for (let i = 0; i < line.length; i += 3) {
      const dz = line[i + 2] - p.z;
      if (dz > 0.25 && dz < 1.1 && Math.hypot(line[i] - x, line[i + 1] - y) < world.width / 2 + 0.15) return true;
    }
  }
  return false;
}
function followCar(dt) {
  if (cameraMode !== 'chase' || !cars[focus]) return;
  const g = cars[focus].model.group;
  forward.set(1, 0, 0).applyQuaternion(g.quaternion).setZ(0).normalize();
  const under = bridgeAbove(g.position, forward);
  wanted.copy(g.position).addScaledVector(forward, under ? -0.75 : -1.6);
  wanted.z += under ? 0.3 : 0.85;
  const k = snap || camera.position.distanceTo(wanted) > 4 ? 1 : 1 - Math.exp(-dt * 7);
  camera.position.lerp(wanted, k);
  look.copy(g.position).addScaledVector(forward, 0.8);
  camera.lookAt(look);
  snap = false;
}

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- panel, lap table, speed plot
const fmt = (v, d = 2) => v === null || v === undefined ? '-' : v.toFixed(d);
function showStats(s) {
  $('speed').textContent = fmt(s.speed);
  const steer = Math.max(-world.max_delta, Math.min(world.max_delta, s.steer));   // the car cannot steer further
  $('steer').textContent = fmt(steer * 180 / Math.PI, 1);
  $('command').textContent = fmt(s.command);
  $('lap').textContent = s.lap;
  $('laptime').textContent = fmt(s.lapTime);
  $('exits').textContent = `${s.exits} / ${s.hits}`;
}

let tableKey = '';
function showLaps(list) {               // list: [{color, name, laps:[s], clean:[bool]}]
  const key = JSON.stringify(list.map(c => [c.name, c.laps.length]));
  if (key === tableKey) return;
  tableKey = key;
  const rows = Math.max(0, ...list.map(c => c.laps.length));
  const best = Math.min(...list.flatMap(c => c.laps.filter((_, i) => c.clean[i])));
  let html = '<table><tr><th>lap</th>' + list.map(c => `<th><span class="dot" style="background:${c.color}"></span></th>`).join('') + '</tr>';
  for (let r = 0; r < rows; r++)
    html += `<tr><td>${r + 1}</td>` + list.map(c => r < c.laps.length
      ? `<td class="${!c.clean[r] ? 'dirty' : c.laps[r] === best ? 'best' : ''}">${c.laps[r].toFixed(2)}</td>` : '<td></td>').join('') + '</tr>';
  $('laps').innerHTML = rows ? html + '</table>' : '<div class="note">No lap finished yet.</div>';
  $('laps').scrollTop = $('laps').scrollHeight;
}

const plot = $('speedplot'), ctx = plot.getContext('2d');
const plotBase = document.createElement('canvas');
plotBase.width = plot.width;
plotBase.height = plot.height;
let plotDirty = true, plotMax = 4;
const px = s => 24 + s / world.length * (plot.width - 30);
const py = v => plot.height - 16 - Math.max(0, v) / plotMax * (plot.height - 22);
function drawPlot(series, dots) {       // series: [{color, points:[[s, v]]}] or null to keep the last drawing
  if (series) {
    plotMax = Math.max(2, Math.ceil(Math.max(0, ...series.map(c => c.points.reduce((m, p) => Math.max(m, p[1]), 0)), ...dots.map(d => d.v))));
    const g = plotBase.getContext('2d');
    g.clearRect(0, 0, plot.width, plot.height);
    g.font = '10px system-ui';
    g.fillStyle = '#8b98aa';
    g.strokeStyle = '#2a3442';
    g.lineWidth = 1;
    for (let v = 0; v <= plotMax; v += Math.ceil(plotMax / 4)) {
      g.beginPath(); g.moveTo(24, py(v)); g.lineTo(plot.width - 6, py(v)); g.stroke();
      g.fillText(v, 6, py(v) + 3);
    }
    const step = world.length > 80 ? 20 : 10;
    for (let s = 0; s <= world.length; s += step) g.fillText(s, px(s) - 5, plot.height - 4);
    for (const c of series) {
      g.strokeStyle = c.color;
      g.globalAlpha = c.alpha ?? 0.85;
      g.lineWidth = 1.3;
      g.beginPath();
      let last = null;
      for (const [s, v] of c.points) {
        if (last === null || Math.abs(s - last) > 2) g.moveTo(px(s), py(v));
        else g.lineTo(px(s), py(v));
        last = s;
      }
      g.stroke();
      g.globalAlpha = 1;
    }
  }
  ctx.clearRect(0, 0, plot.width, plot.height);
  ctx.drawImage(plotBase, 0, 0);
  for (const d of dots) {
    ctx.fillStyle = d.color;
    ctx.beginPath(); ctx.arc(px(d.s), py(d.v), 4, 0, 7); ctx.fill();
  }
}

// ---------------------------------------------------------------- replay
async function replay() {
  const logs = await Promise.all(config.logs.map((_, i) => load(`log${i}.bin`)));
  let series = 0;
  // name the log only when two logs have a driver with the same name
  const drivers = logs.flatMap(l => [...new Set(l.cars.map(c => c.driver))]);
  const clash = new Set(drivers).size < drivers.length;
  logs.forEach((log, li) => {
    const n = log.cars.length;
    log.cars.forEach((info, i) => {
      const color = COLORS[(series + i % log.K) % COLORS.length];
      const driver = info.driver;
      const name = (clash ? `${config.logs[li]}: ` : '') + driver + (n > log.K ? ` #${i}` : '');
      const d = log.data;
      const sample = k => ({
        q: d.qpos.subarray((k * n + i) * 7, (k * n + i) * 7 + 7), vis: d.vis.subarray((k * n + i) * 10, (k * n + i) * 10 + 10),
        speed: d.speed[k * n + i], steer: d.steer[k * n + i], command: d.command[k * n + i], s: d.s[k * n + i],
      });
      addCar(name, color, config.logs.length > 1, { info, log, sample, extra: i >= log.K, path: null });
    });
    series += log.K;
  });
  const duration = Math.max(...logs.map(l => l.steps * l.dt));
  $('title').textContent = 'Replay';
  $('cmdlabel').textContent = 'command m/s';
  $('bar').innerHTML = `<button id="play">Pause</button><input type="range" id="scrub" min="0" max="${duration}" step="0.01" value="0">
    <span id="time"></span><select id="rate"><option value="0.1">0.1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option>
    <option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option><option value="8">8x</option></select>`;
  $('help').textContent = 'space play/pause, left/right 1 s, c camera';
  // start values from the address, e.g. ?t=12.5&cam=chase&rate=2&play=0&car=1
  const query = new URLSearchParams(location.search);
  let t = Math.min(+(query.get('t') ?? 0), duration), playing = query.get('play') !== '0';
  $('rate').value = query.get('rate') ?? '1';
  const setPlaying = p => { playing = p; $('play').textContent = p ? 'Pause' : 'Play'; };
  setPlaying(playing);
  $('play').onclick = () => { if (!playing && t >= duration) t = 0; setPlaying(!playing); $('play').blur(); };
  $('scrub').oninput = e => { t = +e.target.value; };
  $('rate').onchange = e => e.target.blur();
  addEventListener('keydown', e => {
    if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
    if (e.code === 'ArrowRight' || e.code === 'ArrowLeft') { e.preventDefault(); t = Math.max(0, Math.min(duration, t + (e.code === 'ArrowRight' ? 1 : -1))); }
    if (e.code === 'KeyC') cycleCamera();
  });
  const showExtra = () => {
    cars.forEach(c => { c.visible = !c.extra || $('allcars').checked; });
    buildSelector();
  };
  $('allcars').onchange = e => { showExtra(); e.target.blur(); };
  $('allbox').classList.toggle('hidden', !cars.some(c => c.extra));
  $('lidar3d').parentElement.classList.add('hidden');
  showExtra();
  if (query.has('car')) setFocus(+query.get('car'));
  setCamera(query.get('cam') ?? 'orbit');
  let trailKey = '';

  return dt => {
    if (playing) t += dt * +$('rate').value;
    if (t >= duration) { t = duration; setPlaying(false); }
    $('scrub').value = t;
    $('time').textContent = `${t.toFixed(1)} / ${duration.toFixed(1)} s`;
    const dots = [], rows = [];
    const full = $('fulltrail').checked;
    let redrawTrail = `${full} ${Math.floor(t * 20)} ${focus} ${$('allcars').checked}`;
    cars.forEach((c, i) => {
      c.model.group.visible = c.trail.visible = c.visible;
      if (!c.visible) return;
      const { steps, dt: step } = c.log;
      const x = Math.max(0, Math.min(steps - 1, t / step - 1));                   // row k is the state at (k + 1) dt
      const k = Math.floor(x), a = c.sample(k), b = c.sample(Math.min(steps - 1, k + 1));
      place(c.model, a, b, x - k);
      if (redrawTrail !== trailKey) {
        const from = full ? Math.max(0, k - 1999) : Math.max(0, k - TRAIL);
        drawTrail(c.trail, k - from + 1, j => c.sample(from + j).q);
      }
      dots.push({ color: c.color, s: a.s, v: a.speed });
      const done = c.info.edges.filter(e => e <= t).length - 1;                    // laps finished by now
      rows.push({ color: c.color, name: c.name, laps: c.info.laps.slice(0, Math.max(0, done)), clean: c.info.clean });
      if (i === focus) {
        const start = c.info.edges.filter(e => e <= t).pop();
        showStats({ speed: a.speed, steer: a.steer, command: a.command, lap: Math.max(0, done) + 1, lapTime: start === undefined ? null : t - start,
          exits: c.info.exits.filter(e => e <= t).length, hits: c.info.hits.filter(e => e <= t).length });
      }
    });
    trailKey = redrawTrail;
    showLaps(rows);
    drawPlot(plotDirty ? cars.map((c, i) => ({ c, i })).filter(({ c }) => c.visible).map(({ c, i }) => ({
      color: c.color, alpha: i === focus ? 1 : 0.55,
      points: Array.from({ length: c.log.steps }, (_, k) => { const s = c.sample(k); return [s.s, s.speed]; }),
    })) : null, dots);
    plotDirty = false;
  };
}

// ---------------------------------------------------------------- live and drive
function live() {
  const drive = mode === 'drive';
  const frames = [];                    // the newest frames from the server
  let now = null, socket, lost = false, flashTimer, lidarPoints = null, shownMessage = '';
  config.names.forEach((name, i) => addCar(name + (config.truth[i] ? ' (truth)' : ''), COLORS[i % COLORS.length], !config.race && i > 0, { path: [], plot: [], laps: [], clean: [] }));
  $('title').textContent = drive ? 'Drive' : 'Live';
  $('allbox').classList.add('hidden');
  $('lidar3d').parentElement.classList.add('hidden');       // shown when the first scan arrives
  buildSelector();
  setCamera(new URLSearchParams(location.search).get('cam') ?? (drive ? 'chase' : 'orbit'));

  const send = m => { if (socket?.readyState === 1) socket.send(JSON.stringify(m)); };
  $('bar').innerHTML = drive
    ? `<button id="record">Record</button><button id="reset">Put back (R)</button><button id="restart">Restart (T)</button>
       <span>Speed limit</span><input type="range" id="limit" min="0.5" max="6" step="0.1" value="3"><span id="limitvalue">3.0 m/s</span>
       <span id="time" style="flex:1"></span>`
    : `${config.watch ? '' : '<button id="restart">Restart</button>'}<span id="time" style="flex:1"></span>`;
  if (!config.watch) $('restart').onclick = e => { send({ type: 'restart' }); e.target.blur(); };
  let recording = null;
  if (drive) {
    $('record').onclick = e => { send({ type: 'record', on: recording === null }); e.target.blur(); };
    $('reset').onclick = e => { send({ type: 'reset' }); e.target.blur(); };
    $('limit').oninput = e => { $('limitvalue').textContent = (+e.target.value).toFixed(1) + ' m/s'; send({ type: 'limit', speed: +e.target.value }); };
    $('limit').onchange = e => e.target.blur();
    fetch('limit.json').then(r => r.json()).then(v => { $('limit').value = v; $('limitvalue').textContent = v.toFixed(1) + ' m/s'; });
    $('help').textContent = 'W/S or up/down speed, A/D or left/right steer, space brake, R put back, T restart, Enter record, C camera. Gamepad: stick, RT, LT.';
  } else $('help').textContent = 'c camera';

  // keyboard and gamepad -> {steer, throttle, brake}
  const keys = new Set();
  const down = (...codes) => codes.some(c => keys.has(c));
  let lastSent = 0, lastInput = '', padButtons = [];
  function input() {
    if (!drive) return;
    let m = { type: 'input', steer: down('ArrowLeft', 'KeyA') - down('ArrowRight', 'KeyD'), throttle: down('ArrowUp', 'KeyW') - down('ArrowDown', 'KeyS'), brake: keys.has('Space') };
    const pad = [...(navigator.getGamepads?.() ?? [])].find(p => p);
    if (pad) {
      const stick = Math.abs(pad.axes[0]) > 0.08 ? -pad.axes[0] : 0;
      const trigger = (pad.buttons[7]?.value ?? 0) - (pad.buttons[6]?.value ?? 0);
      if (!m.steer && stick) m.steer = stick;
      if (!m.throttle && Math.abs(trigger) > 0.02) m.throttle = trigger;
      m.brake = m.brake || !!pad.buttons[0]?.pressed;
      m.analog = true;
      if (pad.buttons[3]?.pressed && !padButtons[3]) send({ type: 'reset' });
      padButtons = pad.buttons.map(b => b.pressed);
    }
    const text = JSON.stringify(m);
    if (text !== lastInput || performance.now() - lastSent > 100) {
      send(m);
      lastInput = text;
      lastSent = performance.now();
    }
  }
  if (drive) setInterval(input, 40);
  addEventListener('keydown', e => {
    if (e.code === 'KeyC') cycleCamera();
    if (!drive) return;
    if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Enter'].includes(e.code)) e.preventDefault();
    if (e.code === 'KeyR' && !e.repeat) send({ type: 'reset' });
    if (e.code === 'KeyT' && !e.repeat) send({ type: 'restart' });
    if (e.code === 'Enter' && !e.repeat) send({ type: 'record', on: recording === null });
    keys.add(e.code);
    input();
  });
  addEventListener('keyup', e => { keys.delete(e.code); input(); });
  addEventListener('blur', () => { keys.clear(); input(); });

  function receive(frame) {
    const previous = frames.at(-1);
    if (previous && frame.t === previous.t) return;                  // the clock is not running
    if (previous && frame.t < previous.t) {                          // restarted
      frames.length = 0;
      cars.forEach(c => { c.path.length = 0; c.plot.length = 0; });
      now = null;
      tableKey = '';
    }
    frames.push(frame);
    if (frames.length > 40) frames.shift();
    frame.cars.forEach((s, i) => {
      const c = cars[i];
      c.path.push(s.q);
      if (c.path.length > 2000) c.path.shift();
      c.plot.push([s.s, s.speed]);
      if (c.plot.length > 600) c.plot.shift();
      c.laps = s.laps;
      c.clean = s.clean;
    });
    if (drive && frame.cars[0].reset && !previous?.cars[0].reset && previous) {
      $('flash').classList.remove('hidden');
      clearTimeout(flashTimer);
      flashTimer = setTimeout(() => $('flash').classList.add('hidden'), 1500);
    }
    recording = frame.recording;
    if (drive) {
      $('record').textContent = recording === null ? 'Record' : `Stop recording (${recording.toFixed(1)} s)`;
      $('record').classList.toggle('rec', recording !== null);
    }
    $('time').textContent = `time ${frame.t.toFixed(1)} s` + (frame.rtf < 0.9 ? `   slow: ${frame.rtf}x real time` : '');
    if (frame.message !== shownMessage) {
      shownMessage = frame.message;
      $('toast').textContent = shownMessage;
      $('toast').classList.remove('hidden');
      if (!shownMessage.startsWith('recording')) setTimeout(() => $('toast').classList.add('hidden'), 8000);
    }
    if (frame.camera) { $('camera').src = 'data:image/jpeg;base64,' + frame.camera; $('camerabox').classList.remove('hidden'); }
    if (frame.lidar) showLidar(frame.lidar);
    plotDirty = true;
  }

  function showLidar(scan) {
    $('lidarbox').classList.remove('hidden');
    $('lidar3d').parentElement.classList.remove('hidden');
    const L = world.lidar, canvas = $('lidar'), g = canvas.getContext('2d');
    const x0 = canvas.width / 2, y0 = canvas.height * 0.72, scale = 28;                 // pixels per metre
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.strokeStyle = '#2a3442';
    for (const r of [1, 2, 3, 4]) { g.beginPath(); g.arc(x0, y0, r * scale, 0, 7); g.stroke(); }
    g.fillStyle = '#8b98aa';
    g.font = '10px system-ui';
    g.fillText('2D LiDAR, rings every 1 m', 4, 12);
    if (!lidarPoints) {
      lidarPoints = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: '#ef4444', size: 4, sizeAttenuation: false }));
      lidarPoints.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(scan.length * 3), 3));
      lidarPoints.frustumCulled = false;
      cars[0].model.group.add(lidarPoints);
    }
    const pos = lidarPoints.geometry.attributes.position;
    let n = 0;
    g.fillStyle = '#f87171';
    scan.forEach((d, i) => {
      if (d >= L.max - 0.01) return;
      const a = (-L.fov / 2 + L.fov * i / (scan.length - 1)) * Math.PI / 180;
      const x = d * Math.cos(a), y = d * Math.sin(a);                                    // car frame: x ahead, y left
      g.fillRect(x0 - y * scale - 1, y0 - x * scale - 1, 2, 2);
      pos.setXYZ(n++, L.xyz[0] + x, L.xyz[1] + y, L.xyz[2]);
    });
    g.fillStyle = cars[0].color;
    g.fillRect(x0 - 4, y0 - 9, 8, 12);
    lidarPoints.geometry.setDrawRange(0, n);
    pos.needsUpdate = true;
  }

  function connect() {
    socket = new WebSocket(`ws://${location.hostname}:${config.ws_port}/`);
    socket.onmessage = e => {
      const frame = JSON.parse(e.data);
      receive(frame);
      send({ type: 'ack', n: frame.n });          // a slow computer gets fewer frames instead of falling behind
    };
    socket.onopen = () => { if (lost) location.reload(); };
    socket.onclose = () => { lost = true; $('banner').classList.remove('hidden'); setTimeout(connect, 2000); };
  }
  connect();

  return dt => {
    if (!frames.length) return;
    const newest = frames.at(-1).t;
    // draw a little in the past, so there is always a next frame to move towards
    if (now === null || Math.abs(newest - now) > 0.5) now = newest - config.dt;
    now += dt;
    now += (newest - config.dt - now) * Math.min(1, dt * 2);
    now = Math.min(now, newest);
    let k = frames.length - 1;
    while (k > 0 && frames[k - 1].t >= now) k--;
    const a = frames[Math.max(0, k - 1)], b = frames[k];
    const f = b.t > a.t ? Math.max(0, Math.min(1, (now - a.t) / (b.t - a.t))) : 1;
    const full = $('fulltrail').checked;
    cars.forEach((c, i) => {
      place(c.model, a.cars[i], b.cars[i], f);
      const from = full ? 0 : Math.max(0, c.path.length - TRAIL);
      drawTrail(c.trail, c.path.length - from - 1, j => c.path[from + j]);
    });
    if (lidarPoints) lidarPoints.visible = $('lidar3d').checked;
    const s = b.cars[focus];
    showStats({ speed: s.speed, steer: s.steer, command: s.command, lap: s.lap, lapTime: s.lap_time, exits: s.exits, hits: s.hits });
    showLaps(cars);
    drawPlot(plotDirty ? cars.map((c, i) => ({ color: c.color, alpha: i === focus ? 1 : 0.55, points: c.plot })) : null,
      b.cars.map((x, i) => ({ color: cars[i].color, s: x.s, v: x.speed })));
    plotDirty = false;
  };
}

// ---------------------------------------------------------------- main loop
const update = mode === 'replay' ? await replay() : live();
if (mode === 'replay')                  // replay has no websocket: ask now and then whether the server is still there
  setInterval(() => fetch('config.json', { signal: AbortSignal.timeout(2000) })
    .then(() => $('banner').classList.add('hidden'), () => $('banner').classList.remove('hidden')), 2000);

let last = performance.now(), count = 0;
renderer.setAnimationLoop(time => {
  const dt = Math.min(0.1, Math.max(0, (time - last) / 1000));
  last = time;
  update(dt);
  followCar(dt);
  // rings only help from far away
  cars.forEach(c => {
    const d = camera.position.distanceTo(c.model.group.position);
    c.model.ring.visible = d > 6;
    c.model.ring.scale.setScalar(Math.max(0.3, d * 0.012));
  });
  $('plot').classList.toggle('hidden', !$('showplot').checked);
  renderer.render(scene, camera);
  if (++count === 5) document.body.dataset.ready = '1';
});
window.viewer = { cars, camera, controls, setCamera, setFocus };
