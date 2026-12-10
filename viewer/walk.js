// Walk mode for the viewer (?walk=1 or the Walk mode button): pointer-lock mouse look,
// WASD relative to where you look, eye height fixed, and collision with the room
// box and the objects in it. Limits come from configs/walk_mode.json.
import * as THREE from "three";

const DEFAULTS = { max_distance: "auto", margin: 0.3, body_radius: 0.25, speed: 1.4,
  run_multiplier: 3, max_yaw: 75, max_pitch: 35, look_speed: 0.12 };

const clampAbs = (v, lim) => Math.max(-lim, Math.min(lim, v));

export async function setupWalk(v) {
  const { renderer, scene, camera, canvas, meta, pose, state, boxMeshes, fgMeshes, sceneName, params } = v;
  const cfg = { ...DEFAULTS };
  try {
    const r = await fetch("../configs/walk_mode.json", { cache: "no-store" });
    if (r.ok) {
      const j = await r.json();
      Object.assign(cfg, j.default, (j.scenes || {})[sceneName]);
    }
  } catch (e) {
    // no config file: the defaults above are used
  }
  if (params.has("maxdist")) cfg.max_distance = Number(params.get("maxdist"));

  const boxes = meta.boxes;
  const deepest = Math.max(...boxes.map((b) => -b.z[1]));
  const maxDist = cfg.max_distance === "auto" ? Math.max(1.5, 0.6 * deepest) : Number(cfg.max_distance);
  const m = cfg.margin, rad = cfg.body_radius;
  // A room extended past the painting (scripts/extend_room.py) has a front wall,
  // so you can turn all the way around and walk back to it.
  const closed = meta.planes.some((p) => p.name === "s0_front");
  if (closed) cfg.max_yaw = 180;
  const front = closed ? boxes[0].z[0] - m : 1.0;

  // Objects between the floor and eye height block the camera: cutouts, furniture
  // and wall boxes as rectangles on the floor plan, round solids as circles.
  const lo = boxes[0].y[0] + 0.1, hi = 0.1;
  const obstacles = [];
  for (const p of meta.planes) {
    if (p.kind === "lathe") {
      const ys = p.profile.map((q) => q[1]);
      if (Math.max(...ys) < lo || Math.min(...ys) > hi) continue;
      obstacles.push({ cx: p.axis[0], cz: p.axis[1], r: Math.max(...p.profile.map((q) => q[0])) });
    } else if (p.corners && !/^s\d+_/.test(p.name)) {
      const xs = p.corners.map((c) => c[0]), ys = p.corners.map((c) => c[1]), zs = p.corners.map((c) => c[2]);
      if (Math.max(...ys) < lo || Math.min(...ys) > hi) continue;
      obstacles.push({ x: [Math.min(...xs), Math.max(...xs)], z: [Math.min(...zs), Math.max(...zs)] });
    }
  }

  function inRoom(x, z) {
    if (z > front) return false;
    const b0 = boxes[0];
    if (z >= b0.z[0]) return x >= b0.x[0] + m && x <= b0.x[1] - m;
    return boxes.some((b, i) => {
      if (z > b.z[0] || z < b.z[1] || b.y[1] < hi) return false;
      if (x < b.x[0] + m || x > b.x[1] - m) return false;
      // Near this box's back wall, only the opening into the next box is free.
      const next = boxes[i + 1];
      return z >= b.z[1] + m || (next && x >= next.x[0] + m && x <= next.x[1] - m);
    });
  }

  function blocked(x, z) {
    return obstacles.some((o) => o.r !== undefined
      ? Math.hypot(x - o.cx, z - o.cz) < o.r + rad
      : x > o.x[0] - rad && x < o.x[1] + rad && z > o.z[0] - rad && z < o.z[1] + rad);
  }

  const ok = (x, z) => inRoom(x, z) && !blocked(x, z) && Math.hypot(x, z) <= maxDist;

  // Move one axis at a time so the camera slides along walls. If the start is
  // already outside the free space (a preset inside an object), let it move out.
  function moveBy(dx, dz) {
    const stuck = !ok(pose.x, pose.z);
    if (stuck || ok(pose.x + dx, pose.z)) pose.x += dx;
    if (stuck || ok(pose.x, pose.z + dz)) pose.z += dz;
  }

  function step(dt, keys) {
    const d = (a, b) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0);
    const fwd = d("w", "s") + d("arrowup", "arrowdown");
    const side = d("d", "a") + d("arrowright", "arrowleft");
    if (!fwd && !side) return;
    const speed = cfg.speed * (keys.has("shift") ? cfg.run_multiplier : 1) * dt / Math.hypot(fwd, side);
    const yaw = THREE.MathUtils.degToRad(pose.yaw);
    moveBy(speed * (fwd * Math.sin(yaw) + side * Math.cos(yaw)),
           speed * (-fwd * Math.cos(yaw) + side * Math.sin(yaw)));
  }

  function wheel(e) {
    const yaw = THREE.MathUtils.degToRad(pose.yaw);
    const s = -e.deltaY * 0.004;
    moveBy(s * Math.sin(yaw), -s * Math.cos(yaw));
  }

  const hud = document.getElementById("hud");
  const hint = document.getElementById("walk-hint");
  const dot = document.getElementById("crosshair");
  const button = document.getElementById("b-walk");
  const locked = () => document.pointerLockElement === canvas;
  const walk = { active: false, step, wheel, frame };

  // The view is off-center (the vanishing point is the principal point), so
  // straight ahead is the vanishing point's pixel, not the middle of the canvas.
  function showOverlay() {
    hint.hidden = !walk.active || locked();
    dot.hidden = !walk.active || !locked();
    const r = canvas.getBoundingClientRect();
    dot.style.left = `${r.left + (meta.principal[0] / meta.width) * r.width}px`;
    dot.style.top = `${r.top + (meta.principal[1] / meta.height) * r.height}px`;
  }
  addEventListener("resize", showOverlay);

  canvas.addEventListener("pointerdown", () => {
    if (walk.active && !locked()) canvas.requestPointerLock()?.catch?.(() => {});
  });
  document.addEventListener("pointerlockchange", showOverlay);
  // Dragging also turns the view, in case the browser refuses pointer lock.
  document.addEventListener("mousemove", (e) => {
    if (!walk.active || !(locked() || (e.buttons & 1))) return;
    const yaw = pose.yaw + e.movementX * cfg.look_speed;
    pose.yaw = cfg.max_yaw >= 180 ? ((yaw + 540) % 360) - 180 : clampAbs(yaw, cfg.max_yaw);
    pose.pitch = clampAbs(pose.pitch - e.movementY * cfg.look_speed, cfg.max_pitch);
  });

  function setActive(on) {
    walk.active = on;
    if (on) {
      state.wiggle = false;
      pose.y = 0;
    } else {
      if (locked()) document.exitPointerLock();
      pose.yaw = clampAbs(pose.yaw, 30);
      pose.pitch = clampAbs(pose.pitch, 25);
      fgMeshes.forEach((mesh) => (mesh.renderOrder = 10));
    }
    fgMeshes.forEach((mesh) => (mesh.material.depthTest = on && insideRoom(mesh)));
    button.classList.toggle("on", on);
    hud.hidden = !on;
    showOverlay();
  }
  button.onclick = () => setActive(!walk.active);

  // Share of the view that is magenta, measured on a small offscreen render.
  const aspect = meta.height / meta.width;
  const probe = new THREE.WebGLRenderTarget(160, Math.max(1, Math.round(160 * aspect)));
  const buf = new Uint8Array(probe.width * probe.height * 4);
  function magentaShare() {
    renderer.setRenderTarget(probe);
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(probe, 0, 0, probe.width, probe.height, buf);
    renderer.setRenderTarget(null);
    let n = 0;
    for (let i = 0; i < buf.length; i += 4) if (buf[i] > 230 && buf[i + 1] < 40 && buf[i + 2] > 230) n++;
    return (100 * n) / (buf.length / 4);
  }

  // Cutouts are still drawn over the room like classic TIP (some stick out past
  // a wall), but once you move they can cross each other. They all face the
  // original camera, so drawing the farthest in z first gives the right overlap.
  const fgZ = new Map(fgMeshes.map((mesh) => [mesh, mesh.geometry.attributes.position.getZ(0)]));
  // A cutout that fits inside the room is depth tested while walking, so a wall
  // in front of it (a doorway's side, say) hides it the way it should.
  function insideRoom(mesh) {
    const pos = mesh.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      const b = z > boxes[0].z[0] ? boxes[0] : boxes.find((bb) => z <= bb.z[0] + 1e-3 && z >= bb.z[1] - 1e-3);
      if (!b || x < b.x[0] - 0.05 || x > b.x[1] + 0.05 || y > b.y[1] + 0.05) return false;
    }
    return true;
  }
  function sortCutouts() {
    const z = camera.position.z;
    [...fgMeshes].sort((a, b) => Math.abs(fgZ.get(b) - z) - Math.abs(fgZ.get(a) - z))
      .forEach((mesh, i) => (mesh.renderOrder = 10 + i));
  }

  // A painting with a long lens (the Slippers is about 120 mm) is like walking with
  // binoculars, so walk_fov (degrees) eases the lens out once you leave the original
  // camera and back in when you return to it.
  const fov0 = camera.fov;
  let lastFrame = performance.now();
  function easeFov(now) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    if (!cfg.walk_fov) return;
    const away = walk.active && Math.hypot(camera.position.x, camera.position.z) > 0.2;
    const target = away ? cfg.walk_fov : fov0;
    if (Math.abs(camera.fov - target) < 0.01) return;
    camera.fov += (target - camera.fov) * Math.min(1, 3 * dt);
    camera.updateProjectionMatrix();
  }

  // Painted reflections (and things painted on the floor) only look right from the
  // original camera. A scene can list cleaned copies of surfaces under fade in
  // configs/walk_mode.json; they fade in over the first 1.5 m you walk.
  const fades = [];
  for (const [name, file] of Object.entries(cfg.fade || {})) {
    const mesh = boxMeshes.find((b) => b.name === name);
    if (!mesh) continue;
    const tex = await new THREE.TextureLoader().loadAsync(`../scenes/${sceneName}/${file}`);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const over = new THREE.Mesh(mesh.geometry, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide,
      transparent: true, opacity: 0, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }));
    over.visible = false;
    scene.add(over);
    fades.push({ mesh, over });
  }
  function updateFades() {
    const k = Math.min(1, Math.max(0, (Math.hypot(camera.position.x, camera.position.z) - 0.2) / 1.5));
    for (const { mesh, over } of fades) {
      over.visible = walk.active && k > 0 && mesh.material.map !== mesh.userData.raw;
      over.material.opacity = k;
    }
  }

  let frames = 0, last = performance.now();
  function frame(now) {
    frames++;
    easeFov(now);
    updateFades();
    if (walk.active) sortCutouts();
    if (!walk.active || now - last < 250) return;
    const fps = (1000 * frames) / (now - last);
    frames = 0;
    last = now;
    const shown = magentaShare();
    // Same view with every surface's raw texture: what the painting never showed.
    const maps = boxMeshes.map((mesh) => mesh.material.map);
    boxMeshes.forEach((mesh) => (mesh.material.map = mesh.userData.raw));
    const missing = magentaShare();
    boxMeshes.forEach((mesh, i) => (mesh.material.map = maps[i]));
    const fill = state.patch ? "patch copy" : state.diffusion ? "diffusion" : state.fill ? "simple fill (push-pull)" : "none, holes shown";
    const dist = Math.hypot(camera.position.x, camera.position.z);
    hud.textContent =
      `Walk mode · fill: ${fill}\n` +
      `${dist.toFixed(2)} m from the original camera (limit ${maxDist.toFixed(1)} m)\n` +
      `not in the image: ${missing.toFixed(1)}% of view · magenta now: ${shown.toFixed(1)}%\n` +
      `${fps.toFixed(0)} fps`;
  }

  if (params.get("walk") === "1") setActive(true);
  return walk;
}
