// ur-mujoco live viewer: the scene comes from /scene.json, the cars' state from the WebSocket /ws.
// Frame: the simulator's (x, y on the floor, z up, metres).
import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { OBJLoader } from '/static/vendor/OBJLoader.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const hud = document.getElementById('hud');
const sc = await (await fetch('/scene.json')).json();

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(sc.hall ? 0x30302e : 0xb8c4cf);
const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.02, 200);
const [x0, y0, x1, y1] = sc.bounds;
const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), span = Math.max(x1 - x0, y1 - y0);
camera.position.set(cx - 0.3 * span, cy - 0.6 * span, 0.55 * span);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(cx, cy, 0);
controls.update();

// ---------------------------------------------------------------- light
scene.add(new THREE.HemisphereLight(0xfff6ea, 0x6b5a48, sc.hall ? 1.1 : 1.4));
const sun = new THREE.DirectionalLight(0xfff4e6, 2.2);
sun.position.set(cx + 0.25 * span, cy - 0.35 * span, 12);
sun.target.position.set(cx, cy, 0);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
const sh = 0.6 * span + 2;
Object.assign(sun.shadow.camera, { left: -sh, right: sh, top: sh, bottom: -sh, near: 1, far: 40 });
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);
if (sc.hall) {
  for (const [fx, fy] of [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.5]]) {
    const l = new THREE.PointLight(0xfff1dd, 18, 0, 1.6);
    l.position.set(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), 4.2);
    scene.add(l);
  }
}

// ---------------------------------------------------------------- helpers
const texLoader = new THREE.TextureLoader();
function texture(url) {
  const t = texLoader.load(url);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return t;
}
const objLoader = new OBJLoader();
const objCache = new Map();
function loadObj(url) {
  if (!objCache.has(url)) objCache.set(url, objLoader.loadAsync(url));
  return objCache.get(url);
}
function geometryOf(obj) {
  let g = null;
  obj.traverse(o => { if (o.isMesh && !g) g = o.geometry; });
  if (g && !g.attributes.normal) g.computeVertexNormals();
  return g;
}

// ---------------------------------------------------------------- floor and walls
if (!sc.hall) {
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0 + 6, y1 - y0 + 6),
    new THREE.MeshStandardMaterial({ color: 0x8d8f91, roughness: 0.9 }));
  floor.position.set(cx, cy, 0);
  floor.receiveShadow = true;
  scene.add(floor);
}
if (sc.boxes.length) {
  const mat = new THREE.MeshStandardMaterial({ color: 0xd8d8dc, roughness: 0.7 });
  const box = new THREE.BoxGeometry(1, 1, 1);
  const inst = new THREE.InstancedMesh(box, mat, sc.boxes.length);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), zAxis = new THREE.Vector3(0, 0, 1);
  sc.boxes.forEach(([bx, by, hx, hy, yaw], i) => {
    q.setFromAxisAngle(zAxis, yaw);
    m.compose(new THREE.Vector3(bx, by, 0.5 * sc.wall_height), q, new THREE.Vector3(2 * hx, 2 * hy, sc.wall_height));
    inst.setMatrixAt(i, m);
  });
  inst.castShadow = inst.receiveShadow = true;
  scene.add(inst);
}

// ---------------------------------------------------------------- ducts
if (sc.ducts.length) {
  const cloth = new THREE.MeshStandardMaterial({ color: new THREE.Color(...sc.duct.cloth), map: texture(sc.duct.texture), roughness: 0.95 });
  const hoop = new THREE.MeshStandardMaterial({ color: new THREE.Color(...sc.duct.hoop), roughness: 0.45 });
  for (const d of sc.ducts) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(d.v, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(d.uv, 2));
    g.setIndex(d.f);
    g.computeVertexNormals();
    const tube = new THREE.Mesh(g, cloth);
    tube.castShadow = tube.receiveShadow = true;
    const hg = new THREE.BufferGeometry();
    hg.setAttribute('position', new THREE.Float32BufferAttribute(d.hv, 3));
    hg.setIndex(d.hf);
    hg.computeVertexNormals();
    scene.add(tube, new THREE.Mesh(hg, hoop));
  }
}

// ---------------------------------------------------------------- hall
if (sc.hall) {
  const hall = new THREE.Group();
  hall.position.set(sc.hall.pose[0], sc.hall.pose[1], 0);
  hall.rotation.z = sc.hall.pose[2];
  scene.add(hall);
  const mats = {};
  for (const [k, m] of Object.entries(sc.hall.materials)) {
    mats[k] = new THREE.MeshStandardMaterial({ color: new THREE.Color(m.rgba[0], m.rgba[1], m.rgba[2]),
      map: m.texture ? texture(m.texture) : null, roughness: 0.85, metalness: 0.0 });
  }
  for (const m of sc.hall.meshes) {
    loadObj(m.url).then(obj => {
      const mesh = new THREE.Mesh(geometryOf(obj), mats[m.material]);
      mesh.receiveShadow = true;
      hall.add(mesh);
    });
  }
}

// ---------------------------------------------------------------- cars
const cars = [];
const egoColour = 0x2f6fed, otherColour = 0x8a8f98;
for (let k = 0; k < sc.num_cars; k++) {
  const g = new THREE.Group();
  const wheels = {};
  scene.add(g);
  if (sc.car) {
    const mats = {};
    for (const [key, m] of Object.entries(sc.car.materials)) {
      mats[key] = new THREE.MeshStandardMaterial({ color: new THREE.Color(m.rgba[0], m.rgba[1], m.rgba[2]),
        map: m.texture ? texture(m.texture) : null, metalness: m.metallic ?? 0, roughness: m.roughness ?? 0.5 });
    }
    for (const p of sc.car.parts) {
      let parent = g;
      if (p.part !== 'body') {
        if (!wheels[p.part]) {
          const steer = new THREE.Group(), spin = new THREE.Group();
          steer.position.set(...p.centre);
          steer.add(spin); g.add(steer);
          wheels[p.part] = { steer, spin };
        }
        parent = wheels[p.part].spin;
      }
      loadObj(p.url).then(obj => {
        const mesh = new THREE.Mesh(geometryOf(obj), mats[p.material]);
        mesh.castShadow = true; mesh.receiveShadow = true;
        parent.add(mesh);
      });
    }
  } else {
    const b = sc.car_box;
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(b.length, b.width, b.height),
      new THREE.MeshStandardMaterial({ color: k === 0 ? egoColour : otherColour, roughness: 0.5 }));
    mesh.position.set(0.5 * b.length - b.rear, 0, 0.5 * b.height);
    mesh.castShadow = true;
    const db = b.detection_box;
    const box = new THREE.Mesh(new THREE.BoxGeometry(...db.size), new THREE.MeshStandardMaterial({ color: 0xf2f2f2, roughness: 0.6 }));
    box.position.set(...db.centre);
    box.castShadow = true;
    g.add(mesh, box);
  }
  cars.push({ g, wheels });
}

// ---------------------------------------------------------------- scan
const MAXP = 2000;
const scanGeom = new THREE.BufferGeometry();
scanGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * MAXP), 3));
scanGeom.setDrawRange(0, 0);
// drawn on top: the scan hits the collision capsules, which sit just inside the drawn duct tubes
const scanPts = new THREE.Points(scanGeom, new THREE.PointsMaterial({ color: 0xff3b30, size: 0.035, depthTest: false, transparent: true }));
scanPts.renderOrder = 10;
scanPts.frustumCulled = false;   // its bounding sphere would stay the one of the empty start
scene.add(scanPts);
const scanZ = sc.lidar ? sc.base_link_height + sc.lidar.mount[2] : 0.18;

// ---------------------------------------------------------------- state
let state = null, connected = false;
const camBox = document.getElementById('cam'), camImg = document.getElementById('camimg');
if (sc.camera) {
  document.getElementById('camlabel').textContent =
    `what the agent sees: car ${0} front camera (MuJoCo render, ${sc.camera.width}×${sc.camera.height}, ${sc.camera.rate_hz} Hz)`;
}
let camUrl = null;
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'blob';
  ws.onopen = () => { connected = true; };
  ws.onmessage = e => {
    if (typeof e.data === 'string') { state = JSON.parse(e.data); return; }
    const url = URL.createObjectURL(e.data);                // a JPEG: the ego car's camera image
    camImg.onload = () => { if (camUrl) URL.revokeObjectURL(camUrl); camUrl = url; };
    camImg.src = url;
    camBox.style.display = 'block';
  };
  ws.onclose = () => { connected = false; setTimeout(connect, 1000); };
}
connect();

let mode = 'chase', follow = 0, snap = true;
window.addEventListener('keydown', e => {
  if (e.key === '1') { mode = 'chase'; snap = true; }
  if (e.key === '2') { mode = 'orbit'; controls.enabled = true; }
  if (e.key === '3') mode = 'top';
  if (e.key === ']') { follow = (follow + 1) % sc.num_cars; snap = true; }
  if (e.key === '[') { follow = (follow + sc.num_cars - 1) % sc.num_cars; snap = true; }
});
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const chasePos = new THREE.Vector3(), chaseLook = new THREE.Vector3();
let frames = 0, fps = 0, lastT = performance.now();
function frame() {
  requestAnimationFrame(frame);
  if (state) {
    state.cars.forEach((c, k) => {
      const car = cars[k];
      car.g.position.set(c.x, c.y, 0);
      car.g.rotation.z = c.yaw;
      for (const [name, w] of Object.entries(car.wheels)) {
        w.steer.rotation.z = name.startsWith('f') ? c.steer : 0;
        w.spin.rotation.y = c.spin;
      }
    });
    if (state.scan) {
      const p = scanGeom.attributes.position.array, n = Math.min(MAXP, state.scan.length / 2);
      for (let i = 0; i < n; i++) { p[3 * i] = state.scan[2 * i]; p[3 * i + 1] = state.scan[2 * i + 1]; p[3 * i + 2] = scanZ; }
      scanGeom.attributes.position.needsUpdate = true;
      scanGeom.setDrawRange(0, n);
    }
    const c = state.cars[follow];
    if (mode === 'chase') {
      controls.enabled = false;
      const dx = Math.cos(c.yaw), dy = Math.sin(c.yaw);
      chasePos.set(c.x - 1.3 * dx, c.y - 1.3 * dy, 0.6);
      chaseLook.set(c.x + 1.2 * dx, c.y + 1.2 * dy, 0.1);
      if (snap) { camera.position.copy(chasePos); snap = false; } else camera.position.lerp(chasePos, 0.2);
      camera.lookAt(chaseLook);
    } else if (mode === 'top') {
      controls.enabled = false;
      camera.position.set(cx, cy - 0.01, 1.1 * span);
      camera.lookAt(cx, cy, 0);
    }
    const e = state.cars[state.ego];
    hud.textContent = `t ${state.t.toFixed(2)} s   car ${follow}: ${c.v.toFixed(2)} m/s   lap ${c.lap}${c.hit ? '   CONTACT' : ''}\n` +
      `${sc.name} · ${sc.num_cars} car(s) · ${fps} fps${connected ? '' : ' · reconnecting'}`;
  } else {
    hud.textContent = connected ? 'waiting for the simulation…' : 'connecting…';
  }
  if (mode === 'orbit') controls.update();
  renderer.render(scene, camera);
  frames++;
  const now = performance.now();
  if (now - lastT > 1000) { fps = frames; frames = 0; lastT = now; }
}
frame();
