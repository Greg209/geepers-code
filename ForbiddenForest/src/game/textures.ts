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

function fbm(x: number, y: number, seed: number, octaves = 5): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise(x * freq, y * freq, seed + i * 19) * amp;
    freq *= 2.03;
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

/**
 * Converts a scalar heightfield (0..1) into a true tangent-space RGB normal map via Sobel gradients.
 */
function buildNormalCanvasFromHeight(
  heightField: Float32Array,
  w: number,
  h: number,
  strength: number
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(w, h);
  const img = ctx.createImageData(w, h);
  const sample = (x: number, y: number) => {
    const wx = ((x % w) + w) % w;
    const wy = ((y % h) + h) % h;
    return heightField[wy * w + wx];
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dX = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dY = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dZ = 1.0;
      const invLen = 1 / Math.sqrt(dX * dX + dY * dY + dZ * dZ);

      const idx = (y * w + x) * 4;
      img.data[idx] = Math.round((-dX * invLen * 0.5 + 0.5) * 255);
      img.data[idx + 1] = Math.round((-dY * invLen * 0.5 + 0.5) * 255);
      img.data[idx + 2] = Math.round((dZ * invLen * 0.5 + 0.5) * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

export interface ProceduralTextureSet {
  barkMap: THREE.CanvasTexture;
  barkNormal: THREE.CanvasTexture;
  barkRoughness: THREE.CanvasTexture;
  groundMap: THREE.CanvasTexture;
  groundNormal: THREE.CanvasTexture;
  groundRoughness: THREE.CanvasTexture;
  foliageMap: THREE.CanvasTexture;
  fernMap: THREE.CanvasTexture;
  moonMap: THREE.CanvasTexture;
  scaleMap: THREE.CanvasTexture;
  scaleNormal: THREE.CanvasTexture;
  clothMap: THREE.CanvasTexture;
  clothNormal: THREE.CanvasTexture;
  leatherMap: THREE.CanvasTexture;
  leatherNormal: THREE.CanvasTexture;
  wingMap: THREE.CanvasTexture;
  waterNormal: THREE.CanvasTexture;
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
    srgb = true,
    clamp = false
  ): THREE.CanvasTexture => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    tex.wrapT = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    tex.repeat.set(repeatX, repeatY);
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    textures.push(tex);
    return tex;
  };

  // 1. 512x512 Ancient Oak Bark — Albedo, True Normal Map & Roughness Map
  {
    const S = 512;
    const [albC, albCtx] = makeCanvas(S, S);
    const [rghC, rghCtx] = makeCanvas(S, S);
    const albImg = albCtx.createImageData(S, S);
    const rghImg = rghCtx.createImageData(S, S);
    const heights = new Float32Array(S * S);

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const nx = x / S;
        const ny = y / S;
        const warp = fbm(nx * 6, ny * 3, 13, 3) * 0.25;
        const fissure = 1 - Math.abs(fbm((nx + warp) * 18, ny * 3.8, 11, 5) - 0.5) * 2.0;
        const cracks = Math.pow(Math.max(0, fissure), 1.65);
        const micro = fbm(nx * 44, ny * 22, 29, 3);
        const moss = Math.max(0, fbm(nx * 7, ny * 5, 73, 4) - 0.56) * 2.4;
        const lichen = Math.max(0, fbm(nx * 14, ny * 14, 91, 3) - 0.72) * 2.5;
        const h = Math.min(1, Math.max(0, cracks * 0.78 + micro * 0.22));
        heights[y * S + x] = h;

        const idx = (y * S + x) * 4;
        const r = 36 + h * 58 - moss * 18 + lichen * 26;
        const g = 28 + h * 46 + moss * 42 + lichen * 34;
        const b = 22 + h * 34 - moss * 10 + lichen * 22;
        albImg.data[idx] = Math.min(255, Math.max(0, r));
        albImg.data[idx + 1] = Math.min(255, Math.max(0, g));
        albImg.data[idx + 2] = Math.min(255, Math.max(0, b));
        albImg.data[idx + 3] = 255;

        const rough = Math.floor((0.92 - h * 0.16 + moss * 0.08) * 255);
        rghImg.data[idx] = rough;
        rghImg.data[idx + 1] = rough;
        rghImg.data[idx + 2] = rough;
        rghImg.data[idx + 3] = 255;
      }
    }
    albCtx.putImageData(albImg, 0, 0);
    rghCtx.putImageData(rghImg, 0, 0);
    const normC = buildNormalCanvasFromHeight(heights, S, S, 4.2);

    var barkMap = register(albC, 2, 4, true);
    var barkNormal = register(normC, 2, 4, false);
    var barkRoughness = register(rghC, 2, 4, false);
  }

  // 2. 512x512 Woodland Forest Floor — Moss, Damp Loam, Leaf Litter, Pebbles
  {
    const S = 512;
    const [albC, albCtx] = makeCanvas(S, S);
    const [rghC, rghCtx] = makeCanvas(S, S);
    const albImg = albCtx.createImageData(S, S);
    const rghImg = rghCtx.createImageData(S, S);
    const heights = new Float32Array(S * S);

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const nx = x / S;
        const ny = y / S;
        const n1 = fbm(nx * 9, ny * 9, 41, 5);
        const n2 = fbm(nx * 28, ny * 28, 83, 4);
        const pebbles = Math.max(0, fbm(nx * 46, ny * 46, 109, 2) - 0.68) * 3.0;
        const leafLitter = Math.max(0, fbm(nx * 19, ny * 19, 97, 3) - 0.6) * 2.5;
        const dampPatch = Math.max(0, fbm(nx * 5, ny * 5, 131, 3) - 0.62) * 2.5;
        const mossMask = Math.min(1, Math.max(0, n1 * 1.25 - 0.22));
        const h = Math.min(1, Math.max(0, n1 * 0.45 + n2 * 0.35 + pebbles * 0.2));
        heights[y * S + x] = h;

        const idx = (y * S + x) * 4;
        let r = 48 * (1 - mossMask) + 38 * mossMask + leafLitter * 48 + pebbles * 26 + (n2 - 0.5) * 18;
        let g = 37 * (1 - mossMask) + 72 * mossMask + leafLitter * 26 + pebbles * 24 + (n2 - 0.5) * 22;
        let b = 26 * (1 - mossMask) + 28 * mossMask + leafLitter * 10 + pebbles * 20 + (n2 - 0.5) * 12;
        // Damp forest earth darkens slightly and gets lower roughness
        r *= 1 - dampPatch * 0.28;
        g *= 1 - dampPatch * 0.25;
        b *= 1 - dampPatch * 0.2;

        albImg.data[idx] = Math.min(255, Math.max(0, r));
        albImg.data[idx + 1] = Math.min(255, Math.max(0, g));
        albImg.data[idx + 2] = Math.min(255, Math.max(0, b));
        albImg.data[idx + 3] = 255;

        const rough = Math.min(255, Math.max(40, Math.floor((0.88 - dampPatch * 0.45 - pebbles * 0.15) * 255)));
        rghImg.data[idx] = rough;
        rghImg.data[idx + 1] = rough;
        rghImg.data[idx + 2] = rough;
        rghImg.data[idx + 3] = 255;
      }
    }
    albCtx.putImageData(albImg, 0, 0);
    rghCtx.putImageData(rghImg, 0, 0);
    const normC = buildNormalCanvasFromHeight(heights, S, S, 3.6);

    var groundMap = register(albC, 22, 8, true);
    var groundNormal = register(normC, 22, 8, false);
    var groundRoughness = register(rghC, 22, 8, false);
  }

  // 3. 512x512 Photorealistic Oak Branch Foliage Cluster (twigs + 520 lobed serrated leaves)
  {
    const S = 512;
    const [folC, ctx] = makeCanvas(S, S);
    ctx.clearRect(0, 0, S, S);

    // Branching dark oak twigs
    const drawTwig = (x1: number, y1: number, angle: number, len: number, width: number, depth: number) => {
      if (depth <= 0 || len < 18) return;
      const x2 = x1 + Math.cos(angle) * len;
      const y2 = y1 + Math.sin(angle) * len;
      ctx.strokeStyle = '#2d1f15';
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.quadraticCurveTo(
        (x1 + x2) * 0.5 + Math.sin(angle) * 10,
        (y1 + y2) * 0.5 - Math.cos(angle) * 10,
        x2,
        y2
      );
      ctx.stroke();
      drawTwig(x2, y2, angle - 0.45, len * 0.65, width * 0.68, depth - 1);
      drawTwig(x2, y2, angle + 0.42, len * 0.68, width * 0.68, depth - 1);
    };
    for (let b = 0; b < 6; b++) {
      const a = (b / 6) * Math.PI * 2 + 0.3;
      drawTwig(256, 256, a, 108, 6.5, 3);
    }

    const leafPalette = [
      '#132711',
      '#1b3617',
      '#24461d',
      '#2f5823',
      '#3e6929',
      '#51722b',
      '#676627',
      '#764c22',
    ];
    for (let i = 0; i < 520; i++) {
      const angle = hash2d(i, 1, 5) * Math.PI * 2;
      const dist = Math.pow(hash2d(i, 2, 5), 0.64) * 212;
      const cx = 256 + Math.cos(angle) * dist;
      const cy = 256 + Math.sin(angle) * dist;
      const rx = 14 + hash2d(i, 3, 5) * 19;
      const ry = 6 + hash2d(i, 4, 5) * 9;
      const rot = angle + (hash2d(i, 5, 5) - 0.5) * 1.6;
      const lightBias = Math.min(
        leafPalette.length - 1,
        Math.floor((0.2 + (1 - cy / S) * 0.55 + hash2d(i, 6, 5) * 0.42) * leafPalette.length)
      );
      const col = leafPalette[Math.max(0, lightBias)];

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      ctx.fillStyle = col;
      // Lobed oak-style leaf silhouette
      ctx.beginPath();
      ctx.moveTo(-rx, 0);
      ctx.quadraticCurveTo(-rx * 0.55, -ry * 1.15, -rx * 0.15, -ry * 0.72);
      ctx.quadraticCurveTo(rx * 0.2, -ry * 1.4, rx * 0.55, -ry * 0.65);
      ctx.quadraticCurveTo(rx * 0.85, -ry * 0.45, rx, 0);
      ctx.quadraticCurveTo(rx * 0.85, ry * 0.45, rx * 0.55, ry * 0.65);
      ctx.quadraticCurveTo(rx * 0.2, ry * 1.4, -rx * 0.15, ry * 0.72);
      ctx.quadraticCurveTo(-rx * 0.55, ry * 1.15, -rx, 0);
      ctx.closePath();
      ctx.fill();

      // Fine midrib & side veins
      ctx.strokeStyle = 'rgba(200, 232, 165, 0.16)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(-rx * 0.9, 0);
      ctx.lineTo(rx * 0.85, 0);
      ctx.stroke();
      ctx.restore();
    }
    var foliageMap = register(folC, 1, 1, true, true);
  }

  // 4. 256x512 Botanical Pinnate Woodland Fern Frond (alpha cutout)
  {
    const [fernC, ctx] = makeCanvas(256, 512);
    ctx.clearRect(0, 0, 256, 512);
    // Central green-brown stem (rachis)
    ctx.strokeStyle = '#335224';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(128, 504);
    ctx.quadraticCurveTo(132, 260, 128, 16);
    ctx.stroke();

    const pairs = 22;
    for (let i = 0; i < pairs; i++) {
      const t = i / (pairs - 1);
      const y = 472 - t * 444;
      // Tapered lance-shaped frond profile
      const span = Math.sin(Math.pow(t, 0.72) * Math.PI) * 108;
      if (span < 6) continue;
      for (const side of [-1, 1]) {
        const g = ctx.createLinearGradient(128, y, 128 + side * span, y - 16);
        g.addColorStop(0, '#1e3c18');
        g.addColorStop(0.65, '#3b6a28');
        g.addColorStop(1, '#5d8a34');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.moveTo(128, y + 4);
        ctx.quadraticCurveTo(128 + side * span * 0.52, y - 14, 128 + side * span, y - 18);
        ctx.quadraticCurveTo(128 + side * span * 0.52, y + 2, 128, y - 4);
        ctx.closePath();
        ctx.fill();
      }
    }
    var fernMap = register(fernC, 1, 1, true, true);
  }

  // 5. Cratered Full Moon
  {
    const [moonC, ctx] = makeCanvas(256, 256);
    const moonGrad = ctx.createRadialGradient(112, 108, 14, 128, 128, 128);
    moonGrad.addColorStop(0, '#fffff8');
    moonGrad.addColorStop(0.68, '#e3e8f2');
    moonGrad.addColorStop(1, '#a9b6cb');
    ctx.fillStyle = moonGrad;
    ctx.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 55; i++) {
      const cx = hash2d(i, 1, 101) * 256;
      const cy = hash2d(i, 2, 101) * 256;
      const r = 5 + hash2d(i, 3, 101) * 26;
      const alpha = 0.05 + hash2d(i, 4, 101) * 0.14;
      ctx.fillStyle = `rgba(78, 88, 108, ${alpha})`;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
    }
    var moonMap = register(moonC, 1, 1, true);
  }

  // 6. Reptile / Dragon / Cobra Scales (Albedo + True Normal Map)
  {
    const S = 256;
    const [scC, scCtx] = makeCanvas(S, S);
    const heights = new Float32Array(S * S);
    scCtx.fillStyle = '#2c352f';
    scCtx.fillRect(0, 0, S, S);

    const rows = 16;
    const cols = 16;
    const cw = S / cols;
    const ch = S / rows;

    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const row = Math.floor(y / ch);
        const shift = (row % 2) * (cw * 0.5);
        const lx = (((x + shift) % cw) + cw) % cw / cw - 0.5;
        const ly = ((y % ch) + ch) % ch / ch - 0.5;
        const d = Math.sqrt(lx * lx * 1.15 + ly * ly * 1.3);
        heights[y * S + x] = Math.max(0, 1 - d * 1.55);
      }
    }

    for (let row = -1; row <= rows; row++) {
      for (let col = -1; col <= cols; col++) {
        const cx = (col + (row % 2) * 0.5) * cw;
        const cy = row * ch;
        const g = scCtx.createRadialGradient(cx, cy - ch * 0.18, 1, cx, cy, cw * 0.7);
        g.addColorStop(0, '#dde6e0');
        g.addColorStop(0.62, '#7d8f85');
        g.addColorStop(1, '#232b26');
        scCtx.fillStyle = g;
        scCtx.beginPath();
        scCtx.arc(cx, cy, cw * 0.62, 0, Math.PI * 2);
        scCtx.fill();
      }
    }
    const scNorm = buildNormalCanvasFromHeight(heights, S, S, 3.8);
    var scaleMap = register(scC, 3, 3, true);
    var scaleNormal = register(scNorm, 3, 3, false);
  }

  // 7. Woven Medieval Linen/Wool Cloth (Albedo + Normal)
  {
    const S = 256;
    const [cC, cCtx] = makeCanvas(S, S);
    const img = cCtx.createImageData(S, S);
    const heights = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const warp = Math.sin(x * 1.35) * 0.5 + 0.5;
        const weft = Math.sin(y * 1.35) * 0.5 + 0.5;
        const diag = ((x + y) & 4) ? warp : weft;
        const macro = fbm(x / 64, y / 64, 303, 3);
        const h = diag * 0.55 + macro * 0.45;
        heights[y * S + x] = h;
        const idx = (y * S + x) * 4;
        const v = Math.floor(170 + h * 70);
        img.data[idx] = v;
        img.data[idx + 1] = v;
        img.data[idx + 2] = v;
        img.data[idx + 3] = 255;
      }
    }
    cCtx.putImageData(img, 0, 0);
    const normC = buildNormalCanvasFromHeight(heights, S, S, 2.2);
    var clothMap = register(cC, 4, 4, true);
    var clothNormal = register(normC, 4, 4, false);
  }

  // 8. Grained Weathered Leather (Albedo + Normal)
  {
    const S = 256;
    const [lC, lCtx] = makeCanvas(S, S);
    const img = lCtx.createImageData(S, S);
    const heights = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const grain = fbm(x / 10, y / 10, 419, 3);
        const crease = Math.abs(fbm(x / 36, y / 28, 431, 3) - 0.5) * 2;
        const h = grain * 0.65 + crease * 0.35;
        heights[y * S + x] = h;
        const idx = (y * S + x) * 4;
        img.data[idx] = Math.floor(90 + h * 46);
        img.data[idx + 1] = Math.floor(56 + h * 30);
        img.data[idx + 2] = Math.floor(34 + h * 20);
        img.data[idx + 3] = 255;
      }
    }
    lCtx.putImageData(img, 0, 0);
    const normC = buildNormalCanvasFromHeight(heights, S, S, 2.6);
    var leatherMap = register(lC, 2, 2, true);
    var leatherNormal = register(normC, 2, 2, false);
  }

  // 9. Translucent Veined Wing Membrane (Wasp, Wyrm, Demogorgon)
  {
    const [wC, ctx] = makeCanvas(256, 256);
    ctx.clearRect(0, 0, 256, 256);
    const grad = ctx.createLinearGradient(0, 128, 256, 128);
    grad.addColorStop(0, 'rgba(255,255,255,0.88)');
    grad.addColorStop(0.7, 'rgba(230,242,255,0.55)');
    grad.addColorStop(1, 'rgba(200,220,245,0.18)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(8, 128);
    ctx.bezierCurveTo(60, 22, 196, 12, 248, 92);
    ctx.bezierCurveTo(254, 152, 175, 226, 90, 206);
    ctx.bezierCurveTo(44, 194, 18, 162, 8, 128);
    ctx.closePath();
    ctx.fill();

    // Organic structural wing veins
    ctx.strokeStyle = 'rgba(65, 52, 42, 0.72)';
    ctx.lineWidth = 3.2;
    const veins = [
      [10, 128, 130, 56, 236, 86],
      [10, 128, 126, 108, 242, 126],
      [10, 128, 118, 154, 206, 176],
      [10, 128, 86, 180, 146, 202],
    ];
    for (const [x0, y0, cx, cy, x1, y1] of veins) {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.quadraticCurveTo(cx, cy, x1, y1);
      ctx.stroke();
    }
    var wingMap = register(wC, 1, 1, true, true);
  }

  // 10. Pond Water Ripple Normal Map
  {
    const S = 256;
    const heights = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        heights[y * S + x] =
          Math.sin(x * 0.14 + fbm(x / 32, y / 32, 33, 3) * 5.2) * 0.5 + 0.5;
      }
    }
    const wNorm = buildNormalCanvasFromHeight(heights, S, S, 1.8);
    var waterNormal = register(wNorm, 3, 3, false);
  }

  // 11. Soft radial glow sprite
  {
    const [glowC, glowCtx] = makeCanvas(128, 128);
    const glowGrad = glowCtx.createRadialGradient(64, 64, 2, 64, 64, 62);
    glowGrad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    glowGrad.addColorStop(0.28, 'rgba(255, 255, 255, 0.68)');
    glowGrad.addColorStop(0.68, 'rgba(255, 255, 255, 0.15)');
    glowGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
    glowCtx.fillStyle = glowGrad;
    glowCtx.fillRect(0, 0, 128, 128);
    var softGlowMap = register(glowC, 1, 1, true, true);
  }

  // 12. Layered atmospheric mist sprite
  {
    const [mistC, mistCtx] = makeCanvas(256, 256);
    for (let i = 0; i < 28; i++) {
      const cx = 56 + hash2d(i, 1, 205) * 144;
      const cy = 56 + hash2d(i, 2, 205) * 144;
      const r = 38 + hash2d(i, 3, 205) * 64;
      const mg = mistCtx.createRadialGradient(cx, cy, 4, cx, cy, r);
      mg.addColorStop(0, 'rgba(218, 234, 252, 0.085)');
      mg.addColorStop(1, 'rgba(218, 234, 252, 0)');
      mistCtx.fillStyle = mg;
      mistCtx.fillRect(0, 0, 256, 256);
    }
    var mistMap = register(mistC, 1, 1, true, true);
  }

  return {
    barkMap,
    barkNormal,
    barkRoughness,
    groundMap,
    groundNormal,
    groundRoughness,
    foliageMap,
    fernMap,
    moonMap,
    scaleMap,
    scaleNormal,
    clothMap,
    clothNormal,
    leatherMap,
    leatherNormal,
    wingMap,
    waterNormal,
    softGlowMap,
    mistMap,
    dispose: () => {
      textures.forEach((t) => t.dispose());
    },
  };
}
