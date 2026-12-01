import * as THREE from 'three';

const STATE_ENERGY = { idle: 0.28, listening: 0.85, thinking: 0.5, speaking: 0.75 };
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

class VoiceSphere {
  constructor(canvas) {
    this.canvas = canvas;
    this.wrap = canvas.parentElement;
    this.state = 'idle';
    this.energy = STATE_ENERGY.idle;
    this.inputLevel = 0;
    this.outputLevel = 0;
    this.time = 0;
    this.running = false;
    this.ready = false;
  }

  init() {
    try {
      this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, alpha: true, antialias: true });
    } catch (error) {
      this.wrap.classList.add('fallback');
      return false;
    }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
    this.camera.position.z = 6.8;

    this.orb = new THREE.Group();
    this.scene.add(this.orb);

    this.buildParticles();
    this.buildGlow();
    this.buildRings();

    this.resize();
    this.ready = true;
    if (window.ResizeObserver) {
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe(this.wrap);
    }
    this.loop();
    return true;
  }

  buildParticles() {
    const count = window.innerWidth < 700 ? 6500 : 11000;
    this.count = count;
    this.positions = new Float32Array(count * 3);
    this.colors = new Float32Array(count * 3);
    this.particles = new Array(count);
    this.blue = new THREE.Color('#2d79ff');
    this.cyan = new THREE.Color('#6be6ff');
    this.violet = new THREE.Color('#9877ff');

    for (let i = 0; i < count; i += 1) {
      const y = 1 - (i / (count - 1)) * 2;
      this.particles[i] = {
        y,
        radius: Math.sqrt(Math.max(0, 1 - y * y)),
        theta: Math.PI * (3 - Math.sqrt(5)) * i,
        seed: Math.random() * Math.PI * 2,
        jitter: 0.96 + Math.random() * 0.1,
      };
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));

    const material = new THREE.PointsMaterial({
      map: this.particleTexture(),
      size: 0.052,
      vertexColors: true,
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      sizeAttenuation: true,
    });
    this.pointCloud = new THREE.Points(this.geometry, material);
    this.orb.add(this.pointCloud);
  }

  particleTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    gradient.addColorStop(0, 'rgba(255,255,255,1)');
    gradient.addColorStop(0.18, 'rgba(173,243,255,.95)');
    gradient.addColorStop(0.5, 'rgba(82,161,255,.42)');
    gradient.addColorStop(1, 'rgba(50,90,255,0)');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(canvas);
  }

  buildGlow() {
    this.glow = new THREE.Mesh(
      new THREE.SphereGeometry(1.55, 48, 48),
      new THREE.MeshBasicMaterial({
        color: 0x2464ff, transparent: true, opacity: 0.12,
        side: THREE.BackSide, blending: THREE.AdditiveBlending,
      }),
    );
    this.core = new THREE.Mesh(
      new THREE.SphereGeometry(1.38, 48, 48),
      new THREE.MeshBasicMaterial({
        color: 0x102baf, transparent: true, opacity: 0.13, blending: THREE.AdditiveBlending,
      }),
    );
    this.orb.add(this.glow, this.core);
  }

  buildRings() {
    this.rings = new THREE.Group();
    this.orb.add(this.rings);
    for (let i = 0; i < 3; i += 1) {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.78 + i * 0.14, 0.007, 8, 128),
        new THREE.MeshBasicMaterial({
          color: i === 1 ? 0x9a7cff : 0x68dbff,
          transparent: true,
          opacity: 0.2 - i * 0.035,
          blending: THREE.AdditiveBlending,
        }),
      );
      ring.rotation.set(Math.PI / 2 + i * 0.19, i * 0.22, i * 0.36);
      ring.userData.phase = i * 1.2;
      this.rings.add(ring);
    }
  }

  resize() {
    const box = this.wrap.getBoundingClientRect();
    if (!box.width || !box.height) return;
    this.renderer.setSize(box.width, box.height, false);
    this.camera.aspect = box.width / box.height;
    this.camera.updateProjectionMatrix();
  }

  setState(state) {
    this.state = state;
    if (state === 'listening' || state === 'speaking') this.running = true;
    else this.running = false;
  }

  setInputLevel(level) { this.inputLevel = Math.max(0, Math.min(1, level)); }
  setOutputLevel(level) { this.outputLevel = Math.max(0, Math.min(1, level)); }

  targetEnergy() {
    const base = STATE_ENERGY[this.state] ?? STATE_ENERGY.idle;
    const live = this.state === 'listening' ? this.inputLevel
      : this.state === 'speaking' ? this.outputLevel : 0;
    return base + live * (this.state === 'idle' ? 0 : 0.55);
  }

  loop = () => {
    if (!this.ready) return;
    this.time += 0.016;
    const target = this.targetEnergy();
    this.energy += (target - this.energy) * 0.08;

    const signal = this.energy + Math.sin(this.time * 2.8) * (this.running ? 0.1 : 0.025) * (reduceMotion ? 0.4 : 1);
    const amp = reduceMotion ? 0.35 : 1;
    const { positions, colors, particles, count } = this;

    for (let i = 0; i < count; i += 1) {
      const p = particles[i];
      const wave = Math.sin(p.theta * 9 + p.y * 8 + this.time * (1.3 + signal)) * (0.03 + signal * 0.05) * amp;
      const ripple = Math.sin(p.theta * 23 - p.y * 5 - this.time * 1.4 + p.seed) * (0.012 + signal * 0.02) * amp;
      const radius = p.jitter * (1 + wave + ripple + Math.sin(this.time * 1.35 + p.seed) * 0.012 * amp);
      const angle = p.theta + this.time * (0.09 + signal * 0.08) + p.y * 0.22;

      positions[i * 3] = p.radius * radius * Math.cos(angle) * 1.62;
      positions[i * 3 + 1] = p.y * radius * 1.62;
      positions[i * 3 + 2] = p.radius * radius * Math.sin(angle) * 1.62;

      const color = this.blue.clone().lerp(this.cyan, 0.28 + Math.max(0, Math.sin(p.theta * 4 + this.time) * 0.2));
      color.lerp(this.violet, Math.max(0, 0.5 - Math.abs(p.y) * 0.5) * 0.45);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }

    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.attributes.color.needsUpdate = true;

    this.pointCloud.material.size = this.running ? 0.067 : 0.052;
    this.pointCloud.material.opacity = 0.78 + signal * 0.18;
    this.glow.scale.setScalar(1 + signal * 0.1);
    this.core.scale.setScalar(1 + signal * 0.1);
    this.orb.rotation.y = this.time * (0.08 + signal * 0.04);
    this.orb.rotation.x = Math.sin(this.time * 0.3) * 0.035;

    this.rings.children.forEach((ring, i) => {
      ring.rotation.z = this.time * (0.08 + i * 0.015) + ring.userData.phase;
      ring.scale.setScalar(1 + signal * (0.07 + i * 0.02));
      ring.material.opacity = 0.1 + signal * 0.1;
    });

    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this.loop);
  };

  dispose() {
    this.ready = false;
    if (this.observer) this.observer.disconnect();
    if (this.renderer) this.renderer.dispose();
  }
}

const canvas = document.getElementById('orb-canvas');
let sphere = null;
if (canvas) {
  sphere = new VoiceSphere(canvas);
  if (!sphere.init()) sphere = null;
  else window.addEventListener('resize', () => sphere.resize());
}

window.CampusOrb = {
  resize: () => sphere && sphere.resize(),
  setState: (state) => sphere && sphere.setState(state),
  setInputLevel: (level) => sphere && sphere.setInputLevel(level),
  setOutputLevel: (level) => sphere && sphere.setOutputLevel(level),
};
