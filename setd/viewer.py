"""A self-contained web page (three.js from a CDN + your GLB embedded) to walk through a sketch-made scene.

Walk mode : drag to look, W/A/S/D or arrow keys to move, Q/E down/up, mouse wheel = forward/back, on-screen buttons for touch.
Inspect   : click an element (or pick it in the list) -> highlighted; "Inspect" orbits around it; "Fly to" moves the camera there;
            "Only this" hides everything else; "Hide" removes it.
"""
from __future__ import annotations

import base64
import html as _html
import json
import math
from pathlib import Path

THREE = "0.160.0"

_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;background:#15130f;font-family:system-ui,sans-serif;color:#eee;overflow:hidden}
#wrap{position:relative;width:100%;height:100%}
canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}
#panel{position:absolute;top:8px;right:8px;width:210px;max-height:calc(100% - 16px);overflow:auto;background:#000a;border-radius:8px;padding:8px;font-size:12px}
#panel button,#pad button{background:#3a342a;color:#eee;border:1px solid #6a5f4a;border-radius:6px;padding:4px 7px;margin:2px;cursor:pointer;font-size:12px}
#panel button.on{background:#d9822b;color:#111}
#list button{display:block;width:100%;text-align:left}
#info{position:absolute;left:8px;top:8px;background:#000a;border-radius:8px;padding:6px 10px;font-size:12px;max-width:55%}
#pad{position:absolute;left:8px;bottom:8px;background:#0008;border-radius:8px;padding:4px}
#msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:14px;pointer-events:none}
</style></head><body><div id="wrap"><canvas id="c"></canvas>
<div id="info"><b id="hdr">Loading 3D scene…</b><br><span id="sub">drag = look · W A S D / arrows = move · Q E = down / up · wheel = forward / back · click an object to select it</span></div>
<div id="panel"><div>
<button id="bWalk" class="on">Walk</button><button id="bInspect">Inspect</button><button id="bFly">Fly to</button><br>
<button id="bOnly">Only this</button><button id="bHide">Hide</button><button id="bShow">Show all</button><button id="bReset">Reset view</button>
<div style="margin:4px 2px">speed <input id="spd" type="range" min="0.3" max="4" step="0.1" value="1.2" style="width:100px"></div>
</div><div id="list"></div></div>
<div id="pad"><button data-k="KeyW">▲</button><button data-k="KeyS">▼</button><button data-k="KeyA">◀</button><button data-k="KeyD">▶</button><button data-k="KeyE">⤒</button><button data-k="KeyQ">⤓</button></div>
<div id="msg"></div></div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@__V__/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@__V__/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const ELEMS = __ELEMS__, VFOV = __VFOV__, GLB64 = "__GLB__";
const $ = id => document.getElementById(id);
const canvas = $('c'), renderer = new THREE.WebGLRenderer({canvas, antialias:true});
renderer.setPixelRatio(Math.min(Math.max(devicePixelRatio, 1.5), 2));  // never below 1.5x: sharper on ordinary screens
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x15130f);
const cam = new THREE.PerspectiveCamera(VFOV, 1, 0.05, 200);
const orbit = new OrbitControls(cam, canvas); orbit.enabled = false; orbit.enableDamping = true;
let yaw = 0, pitch = 0, mode = 'walk', selected = null, nodes = {};
const home = {pos: new THREE.Vector3(0,0,0), yaw: 0, pitch: 0};
function resize(){ const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); cam.aspect = w/Math.max(h,1); cam.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
function applyLook(){ cam.rotation.set(pitch, yaw, 0, 'YXZ'); }

// ---- load
const bin = Uint8Array.from(atob(GLB64), c => c.charCodeAt(0)).buffer;
new GLTFLoader().parse(bin, '', gltf => {
  scene.add(gltf.scene);
  const aniso = renderer.capabilities.getMaxAnisotropy();
  gltf.scene.traverse(o => { if (o.isMesh && o.material && o.material.map){ const t = o.material.map;   // crisp at any distance and angle
    t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; } });
  gltf.scene.traverse(o => { if (o.isMesh) { o.userData.node = o.parent && o.parent.name ? o.parent.name : o.name; } });
  gltf.scene.children.forEach(n => { nodes[n.name] = n; n.traverse(o => { if (o.isMesh) o.userData.node = n.name; }); });
  $('hdr').textContent = Object.keys(nodes).length - 1 + ' elements · scene ready';
  buildList(); loop();
}, err => { $('msg').textContent = 'Could not load the 3D scene: ' + err; });

// ---- element list + selection
function pretty(n){ return n === 'background' ? 'background' : n.replace(/^\d+_/, '').replace(/_/g, ' '); }
function buildList(){
  const box = $('list'); box.innerHTML = '';
  Object.keys(nodes).forEach(n => { const b = document.createElement('button'); b.textContent = pretty(n); b.dataset.n = n; b.onclick = () => select(n); box.appendChild(b); });
}
const hiMat = new Map();
function setHighlight(name, on){
  const n = nodes[name]; if (!n) return;
  n.traverse(o => { if (!o.isMesh) return;
    if (on){ if (!hiMat.has(o)){ hiMat.set(o, o.material); const m = o.material.clone(); m.color.setRGB(1.0, 0.62, 0.3); o.material = m; } }
    else if (hiMat.has(o)){ o.material = hiMat.get(o); hiMat.delete(o); } });
}
function select(name){
  if (selected) setHighlight(selected, false);
  selected = name; if (name && name !== 'background') setHighlight(name, true);
  document.querySelectorAll('#list button').forEach(b => b.classList.toggle('on', b.dataset.n === name));
  const info = ELEMS[name] || {};
  if (name){ const s = info.size ? ' · about ' + info.size.map(v => v.toFixed(1)).join(' × ') + ' m' : ''; const d = info.distance ? ' · ' + info.distance.toFixed(1) + ' m away' : '';
    $('sub').textContent = pretty(name) + s + d; }
}
function box(name){ const b = new THREE.Box3(); if (nodes[name]) b.setFromObject(nodes[name]); return b; }

// ---- modes
function setMode(m){
  mode = m; $('bWalk').classList.toggle('on', m === 'walk'); $('bInspect').classList.toggle('on', m === 'inspect');
  if (m === 'inspect' && selected && selected !== 'background'){
    const b = box(selected), c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
    const r = Math.max(s.x, s.y, s.z, 0.3);
    orbit.target.copy(c); orbit.enabled = true;
    const dir = cam.position.clone().sub(c); if (dir.lengthSq() < 1e-4) dir.set(0, 0.2, 1);
    cam.position.copy(c.clone().add(dir.normalize().multiplyScalar(r * 1.8))); orbit.update();
  } else { orbit.enabled = false; mode = 'walk'; $('bWalk').classList.add('on'); $('bInspect').classList.remove('on');
    const e = new THREE.Euler().setFromQuaternion(cam.quaternion, 'YXZ'); yaw = e.y; pitch = e.x; }
}
$('bWalk').onclick = () => setMode('walk');
$('bInspect').onclick = () => { if (!selected || selected === 'background') $('sub').textContent = 'Pick an element first (click it or choose it in the list).'; else setMode('inspect'); };
$('bFly').onclick = () => { if (!selected || selected === 'background') return; setMode('walk');
  const b = box(selected), c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3()), r = Math.max(s.x, s.y, 0.3);
  const dest = new THREE.Vector3(c.x, c.y, b.max.z + r * 1.6); fly(dest, c); };
$('bOnly').onclick = () => { Object.keys(nodes).forEach(n => nodes[n].visible = (n === selected)); };
$('bHide').onclick = () => { if (selected && nodes[selected]) nodes[selected].visible = false; };
$('bShow').onclick = () => { Object.keys(nodes).forEach(n => nodes[n].visible = true); };
$('bReset').onclick = () => { setMode('walk'); cam.position.copy(home.pos); yaw = home.yaw; pitch = home.pitch; applyLook(); Object.keys(nodes).forEach(n => nodes[n].visible = true); };
let flight = null;
function fly(dest, look){ const m = new THREE.Matrix4().lookAt(dest, look, new THREE.Vector3(0,1,0)); const q = new THREE.Quaternion().setFromRotationMatrix(m);
  flight = {t:0, p0: cam.position.clone(), p1: dest, q0: cam.quaternion.clone(), q1: q}; }

// ---- walk controls
const keys = {}; addEventListener('keydown', e => { keys[e.code] = true; if (e.code.startsWith('Arrow')) e.preventDefault(); }); addEventListener('keyup', e => keys[e.code] = false);
document.querySelectorAll('#pad button').forEach(b => { const k = b.dataset.k; b.onpointerdown = () => keys[k] = true; b.onpointerup = b.onpointerleave = () => keys[k] = false; });
let drag = null;
canvas.addEventListener('pointerdown', e => { drag = {x:e.clientX, y:e.clientY, moved:0}; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
  if (mode === 'walk'){ yaw -= dx * 0.004; pitch = Math.max(-1.3, Math.min(1.3, pitch - dy * 0.004)); applyLook(); } });
canvas.addEventListener('pointerup', e => { if (drag && drag.moved < 5) pick(e); drag = null; });
canvas.addEventListener('wheel', e => { if (mode !== 'walk') return; e.preventDefault(); const d = new THREE.Vector3(); cam.getWorldDirection(d); cam.position.addScaledVector(d, -e.deltaY * 0.005 * $('spd').value); }, {passive:false});
const ray = new THREE.Raycaster();
function pick(e){ const r = canvas.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left)/r.width)*2 - 1, -((e.clientY - r.top)/r.height)*2 + 1), cam);
  const meshes = []; scene.traverse(o => { if (o.isMesh && o.visible && o.parent.visible) meshes.push(o); });
  const hit = ray.intersectObjects(meshes, false)[0]; if (hit) select(hit.object.userData.node); }
const clock = new THREE.Clock();
function loop(){ requestAnimationFrame(loop); const dt = Math.min(clock.getDelta(), 0.1);
  if (flight){ flight.t = Math.min(1, flight.t + dt / 1.2); const k = flight.t * flight.t * (3 - 2 * flight.t); cam.position.lerpVectors(flight.p0, flight.p1, k); cam.quaternion.slerpQuaternions(flight.q0, flight.q1, k);
    if (flight.t >= 1){ const e = new THREE.Euler().setFromQuaternion(cam.quaternion, 'YXZ'); yaw = e.y; pitch = e.x; flight = null; } }
  else if (mode === 'walk'){ const v = $('spd').value * dt * 2; const f = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw)), r = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    if (keys.KeyW || keys.ArrowUp) cam.position.addScaledVector(f, v); if (keys.KeyS || keys.ArrowDown) cam.position.addScaledVector(f, -v);
    if (keys.KeyD || keys.ArrowRight) cam.position.addScaledVector(r, v); if (keys.KeyA || keys.ArrowLeft) cam.position.addScaledVector(r, -v);
    if (keys.KeyE) cam.position.y += v; if (keys.KeyQ) cam.position.y -= v; }
  else orbit.update();
  renderer.render(scene, cam); }
applyLook();
</script></body></html>"""


def vfov_from(hfov_deg: float, aspect: float) -> float:
    """Horizontal field of view + width/height -> vertical field of view (what three.js wants)."""
    return math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) / aspect))


def viewer_html(glb_path, elements: dict, fov: float, aspect: float, title: str = "SetVisionAI walk-through") -> str:
    """Return the complete HTML page (GLB embedded as base64)."""
    glb64 = base64.b64encode(Path(glb_path).read_bytes()).decode()
    page = (_PAGE.replace("__TITLE__", _html.escape(title)).replace("__V__", THREE)
            .replace("__ELEMS__", json.dumps(elements).replace("</", "<\\/"))
            .replace("__VFOV__", f"{vfov_from(fov, aspect):.2f}").replace("__GLB__", glb64))
    return page


def iframe_html(page: str, height: int = 560) -> str:
    """Wrap a viewer page for gr.HTML (srcdoc iframe)."""
    return (f'<iframe srcdoc="{_html.escape(page, quote=True)}" style="width:100%;height:{height}px;border:0;border-radius:8px" '
            f'allow="fullscreen" allowfullscreen></iframe>')
