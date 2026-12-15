import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { MeshData } from './geom';

export class Preview {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(35, 1, 0.1, 5000);
  controls: OrbitControls;
  mesh: THREE.Mesh | null = null;
  bed: THREE.LineSegments | null = null;
  mat: THREE.MeshStandardMaterial;
  private needs = true;
  private fitted = false;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.8;
    host.appendChild(this.renderer.domElement);
    const pm = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.55;
    this.mat = new THREE.MeshStandardMaterial({ color: 0x8f959b, metalness: 0.9, roughness: 0.42 });
    const key = new THREE.DirectionalLight(0xffffff, 1.1);
    key.position.set(-1.6, 1.2, 0.9);
    const fill = new THREE.DirectionalLight(0xbfd4ff, 0.35);
    fill.position.set(1.5, -1, 0.6);
    this.scene.add(key, fill, new THREE.AmbientLight(0xffffff, 0.08));
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener('change', () => (this.needs = true));
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    const loop = () => {
      requestAnimationFrame(loop);
      if (this.controls.update() || this.needs) {
        this.needs = false;
        this.renderer.render(this.scene, this.camera);
      }
    };
    loop();
  }

  resize() {
    const w = this.host.clientWidth || 300,
      h = this.host.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.needs = true;
  }

  setMesh(m: MeshData | null) {
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
      this.mesh = null;
    }
    if (!m) {
      this.needs = true;
      return;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(m.pos, 3));
    g.setIndex(new THREE.BufferAttribute(m.idx, 1));
    // smooth shading on gentle curves (domes), crisp on real edges
    const flat = toCreasedNormals(g, Math.PI / 9);
    g.dispose();
    flat.computeBoundingBox();
    const bb = flat.boundingBox!;
    const c = bb.getCenter(new THREE.Vector3());
    flat.translate(-c.x, -c.y, -c.z);
    this.mesh = new THREE.Mesh(flat, this.mat);
    this.scene.add(this.mesh);
    const size = bb.getSize(new THREE.Vector3());
    if (!this.fitted || Math.abs(this.lastSize - Math.max(size.x, size.y)) > this.lastSize * 0.3) this.fit(size);
    this.needs = true;
  }

  private lastSize = 1;
  fit(size?: THREE.Vector3) {
    const s = size ? Math.max(size.x, size.y, 1) : this.lastSize;
    this.lastSize = s;
    const d = s / (2 * Math.tan((this.camera.fov * Math.PI) / 360)) * 1.35;
    this.camera.position.set(-d * 0.15, -d * 0.75, d * 0.68);
    this.camera.up.set(0, 0, 1);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
    this.fitted = true;
    this.needs = true;
  }

  view(which: 'front' | 'back' | 'side') {
    const d = this.camera.position.distanceTo(this.controls.target);
    if (which === 'front') this.camera.position.set(0, -d * 0.35, d * 0.94);
    if (which === 'back') this.camera.position.set(0, -d * 0.35, -d * 0.94);
    if (which === 'side') this.camera.position.set(d * 0.8, -d * 0.6, d * 0.05);
    this.controls.update();
    this.needs = true;
  }
}
