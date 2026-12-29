import * as THREE from 'three';

function hash2d(x: number, y: number, seed: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise(x: number, y: number, seed: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const a = hash2d(xi, yi, seed);
  const b = hash2d(xi + 1, yi, seed);
  const c = hash2d(xi, yi + 1, seed);
  const d = hash2d(xi + 1, yi + 1, seed);
  return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v;
}

function fbm(x: number, y: number, seed: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise(x * freq, y * freq, seed + i * 19) * amp;
    freq *= 2.02;
    amp *= 0.5;
  }
  return sum;
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

export interface ProceduralTextureSet {
  barkMap: THREE.CanvasTexture;
  barkBump: THREE.CanvasTexture;
  groundMap: THREE.CanvasTexture;
  groundBump: THREE.CanvasTexture;
  foliageMap: THREE.CanvasTexture;
  moonMap: THREE.CanvasTexture;
  scaleMap: THREE.CanvasTexture;
  scaleBump: THREE.CanvasTexture;
  waterBump: THREE.CanvasTexture;
  softGlowMap: THREE.CanvasTexture;
  mistMap: THREE.CanvasTexture;
  dispose: () => void;
}

export function createProceduralTextures(): ProceduralTextureSet {
  const textures: THREE.CanvasTexture[] = [];
  const register = (
    canvas: HTMLCanvasElement,
    repeatX = 1,
    repeatY = 1,
    srgb = true
  ): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeatX, repeatY);
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.needsUpdate = true;
    textures.push(tex);
    return tex;
  };

  // 1. Realistic ancient oak bark diffuse + bump
  const [barkC, barkCtx] = makeCanvas(256, 256);
  const [barkBC, barkBCtx] = makeCanvas(256, 256);
  const barkImg = barkCtx.createImageData(256, 256);
  const barkBImg = barkBCtx.createImageData(256, 256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const idx = (y * 256 + x) * 4;
      const nx = x / 256;
      const ny = y / 256;
      const ridge = Math.abs(fbm(nx * 14, ny * 3.5, 11, 5) - 0.5) * 2;
      const fine = fbm(nx * 36, ny * 18, 29, 3);
      const moss = Math.max(0, fbm(nx * 6, ny * 6, 73, 4) - 0.58) * 2.2;
      const h = Math.min(1, Math.max(0, ridge * 0.72 + fine * 0.28));
      const baseR = 46 + h * 46 - moss * 14;
      const baseG = 35 + h * 36 + moss * 34;
      const baseB = 26 + h * 24 - moss * 6;
      barkImg.data[idx] = Math.min(255, Math.max(0, baseR));
      barkImg.data[idx + 1] = Math.min(255, Math.max(0, baseG));
      barkImg.data[idx + 2] = Math.min(255, Math.max(0, baseB));
      barkImg.data[idx + 3] = 255;

      const bv = Math.floor(h * 255);
      barkBImg.data[idx] = bv;
      barkBImg.data[idx + 1] = bv;
      barkBImg.data[idx + 2] = bv;
      barkBImg.data[idx + 3] = 255;
    }
  }
  barkCtx.putImageData(barkImg, 0, 0);
  barkBCtx.putImageData(barkBImg, 0, 0);
  const barkMap = register(barkC, 2, 4, true);
  const barkBump = register(barkBC, 2, 4, false);

  // 2. Lush mossy forest floor + woodland dirt path
  const [gndC, gndCtx] = makeCanvas(512, 512);
  const [gndBC, gndBCtx] = makeCanvas(512, 512);
  const gndImg = gndCtx.createImageData(512, 512);
  const gndBImg = gndBCtx.createImageData(512, 512);
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const idx = (y * 512 + x) * 4;
      const nx = x / 512;
      const ny = y / 512;
      const n1 = fbm(nx * 10, ny * 10, 41, 5);
      const n2 = fbm(nx * 34, ny * 34, 83, 3);
      const leafLitter = Math.max(0, fbm(nx * 18, ny * 18, 97, 3) - 0.62) * 2.5;
      // Subtle muddy woodland clearing path along middle bands
      const grassMix = Math.min(1, Math.max(0, n1 * 1.15 - 0.15));
      let r = 42 * (1 - grassMix) + 34 * grassMix + leafLitter * 42 + (n2 - 0.5) * 18;
      let g = 32 * (1 - grassMix) + 64 * grassMix + leafLitter * 20 + (n2 - 0.5) * 22;
      let b = 22 * (1 - grassMix) + 26 * grassMix + leafLitter * 6 + (n2 - 0.5) * 12;
      gndImg.data[idx] = Math.min(255, Math.max(0, r));
      gndImg.data[idx + 1] = Math.min(255, Math.max(0, g));
      gndImg.data[idx + 2] = Math.min(255, Math.max(0, b));
      gndImg.data[idx + 3] = 255;

      const bh = Math.min(255, Math.max(0, Math.floor((n1 * 0.5 + n2 * 0.5) * 255)));
      gndBImg.data[idx] = bh;
      gndBImg.data[idx + 1] = bh;
      gndBImg.data[idx + 2] = bh;
      gndBImg.data[idx + 3] = 255;
    }
  }
  gndCtx.putImageData(gndImg, 0, 0);
  gndBCtx.putImageData(gndBImg, 0, 0);
  const groundMap = register(gndC, 24, 8, true);
  const groundBump = register(gndBC, 24, 8, false);

  // 3. High-detail 512x512 botanical oak-branch foliage cluster (alpha texture with twigs & shaded leaves)
  const [folC, folCtx] = makeCanvas(512, 512);
  folCtx.clearRect(0, 0, 512, 512);

  // Subtle woody twigs radiating from center
  folCtx.strokeStyle = '#2d2016';
  for (let b = 0; b < 9; b++) {
    const a = (b / 9) * Math.PI * 2 + hash2d(b, 9, 12) * 0.4;
    const len = 110 + hash2d(b, 10, 12) * 90;
    folCtx.lineWidth = 4 + hash2d(b, 11, 12) * 3;
    folCtx.beginPath();
    folCtx.moveTo(256, 256);
    folCtx.quadraticCurveTo(
      256 + Math.cos(a + 0.25) * len * 0.55,
      256 + Math.sin(a + 0.25) * len * 0.55,
      256 + Math.cos(a) * len,
      256 + Math.sin(a) * len
    );
    folCtx.stroke();
  }

  // Dense layered individual veined leaves (dark interior shadow leaves -> bright moonlit outer leaves)
  const leafPalette = [
    '#142912',
    '#1c3818',
    '#24481e',
    '#2f5924',
    '#3d6829',
    '#516f2a',
    '#665e25',
    '#6f451f',
  ];
  for (let i = 0; i < 420; i++) {
    const angle = hash2d(i, 1, 5) * Math.PI * 2;
    const dist = Math.pow(hash2d(i, 2, 5), 0.62) * 205;
    const cx = 256 + Math.cos(angle) * dist;
    const cy = 256 + Math.sin(angle) * dist;
    const rx = 16 + hash2d(i, 3, 5) * 20;
    const ry = 7 + hash2d(i, 4, 5) * 10;
    const rot = angle + (hash2d(i, 5, 5) - 0.5) * 1.4;
    // Outer/upper leaves catch more moonlight
    const lightBias = Math.min(
      leafPalette.length - 1,
      Math.floor((0.25 + (1 - cy / 512) * 0.55 + hash2d(i, 6, 5) * 0.45) * leafPalette.length)
    );
    const col = leafPalette[Math.max(0, lightBias)];
    folCtx.save();
    folCtx.translate(cx, cy);
    folCtx.rotate(rot);

    // Pointed organic leaf silhouette
    folCtx.fillStyle = col;
    folCtx.beginPath();
    folCtx.moveTo(-rx, 0);
    folCtx.quadraticCurveTo(-rx * 0.2, -ry * 1.35, rx, 0);
    folCtx.quadraticCurveTo(-rx * 0.2, ry * 1.35, -rx, 0);
    folCtx.closePath();
    folCtx.fill();

    // Subtle central vein highlight
    folCtx.strokeStyle = 'rgba(185, 220, 155, 0.14)';
    folCtx.lineWidth = 1;
    folCtx.beginPath();
    folCtx.moveTo(-rx * 0.85, 0);
    folCtx.lineTo(rx * 0.8, 0);
    folCtx.stroke();
    folCtx.restore();
  }
  const foliageMap = register(folC, 1, 1, true);
  foliageMap.wrapS = THREE.ClampToEdgeWrapping;
  foliageMap.wrapT = THREE.ClampToEdgeWrapping;

  // 4. Cratered full moon texture
  const [moonC, moonCtx] = makeCanvas(256, 256);
  const moonGrad = moonCtx.createRadialGradient(116, 112, 16, 128, 128, 128);
  moonGrad.addColorStop(0, '#fffef7');
  moonGrad.addColorStop(0.7, '#e2e6ee');
  moonGrad.addColorStop(1, '#aeb8c9');
  moonCtx.fillStyle = moonGrad;
  moonCtx.fillRect(0, 0, 256, 256);
  // Lunar maria & craters
  for (let i = 0; i < 42; i++) {
    const cx = hash2d(i, 1, 101) * 256;
    const cy = hash2d(i, 2, 101) * 256;
    const r = 6 + hash2d(i, 3, 101) * 28;
    const alpha = 0.06 + hash2d(i, 4, 101) * 0.14;
    moonCtx.fillStyle = `rgba(92, 102, 120, ${alpha})`;
    moonCtx.beginPath();
    moonCtx.arc(cx, cy, r, 0, Math.PI * 2);
    moonCtx.fill();
  }
  const moonMap = register(moonC, 1, 1, true);

  // 5. Reptilian / Dragon / Cobra scale texture + bump
  const [scC, scCtx] = makeCanvas(256, 256);
  const [scBC, scBCtx] = makeCanvas(256, 256);
  scCtx.fillStyle = '#3a4a3a';
  scCtx.fillRect(0, 0, 256, 256);
  scBCtx.fillStyle = '#202020';
  scBCtx.fillRect(0, 0, 256, 256);
  const rows = 16;
  const cols = 16;
  const cw = 256 / cols;
  const ch = 256 / rows;
  for (let row = -1; row <= rows; row++) {
    for (let col = -1; col <= cols; col++) {
      const cx = (col + (row % 2) * 0.5) * cw;
      const cy = row * ch;
      const g = scCtx.createRadialGradient(cx, cy - ch * 0.2, 1, cx, cy, cw * 0.72);
      g.addColorStop(0, '#c8d6cc');
      g.addColorStop(0.65, '#6a7a70');
      g.addColorStop(1, '#222826');
      scCtx.fillStyle = g;
      scCtx.beginPath();
      scCtx.arc(cx, cy, cw * 0.62, 0, Math.PI * 2);
      scCtx.fill();

      const bg = scBCtx.createRadialGradient(cx, cy - ch * 0.15, 1, cx, cy, cw * 0.68);
      bg.addColorStop(0, '#ffffff');
      bg.addColorStop(0.75, '#7a7a7a');
      bg.addColorStop(1, '#101010');
      scBCtx.fillStyle = bg;
      scBCtx.beginPath();
      scBCtx.arc(cx, cy, cw * 0.62, 0, Math.PI * 2);
      scBCtx.fill();
    }
  }
  const scaleMap = register(scC, 2, 2, true);
  const scaleBump = register(scBC, 2, 2, false);

  // 6. Woodland pond water bump texture
  const [wC, wCtx] = makeCanvas(256, 256);
  const wImg = wCtx.createImageData(256, 256);
  for (let y = 0; y < 256; y++) {
    for (let x = 0; x < 256; x++) {
      const idx = (y * 256 + x) * 4;
      const v = Math.floor(
        (Math.sin(x * 0.15 + fbm(x / 32, y / 32, 33, 3) * 5) * 0.5 + 0.5) * 255
      );
      wImg.data[idx] = v;
      wImg.data[idx + 1] = v;
      wImg.data[idx + 2] = v;
      wImg.data[idx + 3] = 255;
    }
  }
  wCtx.putImageData(wImg, 0, 0);
  const waterBump = register(wC, 3, 3, false);

  // 7. Soft radial glow sprite
  const [glowC, glowCtx] = makeCanvas(128, 128);
  const glowGrad = glowCtx.createRadialGradient(64, 64, 2, 64, 64, 62);
  glowGrad.addColorStop(0, 'rgba(255, 255, 255, 1)');
  glowGrad.addColorStop(0.3, 'rgba(255, 255, 255, 0.65)');
  glowGrad.addColorStop(0.7, 'rgba(255, 255, 255, 0.14)');
  glowGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
  glowCtx.fillStyle = glowGrad;
  glowCtx.fillRect(0, 0, 128, 128);
  const softGlowMap = register(glowC, 1, 1, true);
  softGlowMap.wrapS = THREE.ClampToEdgeWrapping;
  softGlowMap.wrapT = THREE.ClampToEdgeWrapping;

  // 8. Layered atmospheric mist sprite
  const [mistC, mistCtx] = makeCanvas(256, 256);
  for (let i = 0; i < 24; i++) {
    const cx = 64 + hash2d(i, 1, 205) * 128;
    const cy = 64 + hash2d(i, 2, 205) * 128;
    const r = 36 + hash2d(i, 3, 205) * 60;
    const mg = mistCtx.createRadialGradient(cx, cy, 4, cx, cy, r);
    mg.addColorStop(0, 'rgba(220, 235, 255, 0.08)');
    mg.addColorStop(1, 'rgba(220, 235, 255, 0)');
    mistCtx.fillStyle = mg;
    mistCtx.fillRect(0, 0, 256, 256);
  }
  const mistMap = register(mistC, 1, 1, true);
  mistMap.wrapS = THREE.ClampToEdgeWrapping;
  mistMap.wrapT = THREE.ClampToEdgeWrapping;

  return {
    barkMap,
    barkBump,
    groundMap,
    groundBump,
    foliageMap,
    moonMap,
    scaleMap,
    scaleBump,
    waterBump,
    softGlowMap,
    mistMap,
    dispose: () => {
      textures.forEach((t) => t.dispose());
    },
  };
}
