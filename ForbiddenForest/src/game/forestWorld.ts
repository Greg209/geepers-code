import * as THREE from 'three';
import { WORLD_WIDTH } from './config';
import { ProceduralTextureSet } from './textures';
import { StageDefinition } from './types';

interface ParallaxItem {
  object: THREE.Object3D;
  baseX: number;
  parallax: number;
  wrapSpan: number;
  swayPhase: number;
  swayAmp: number;
}

interface FireworkBurst {
  points: THREE.Points;
  velocities: Float32Array;
  age: number;
  maxAge: number;
}

function seededRand(seed: number): number {
  const s = Math.sin(seed * 91.3458) * 47453.5453;
  return s - Math.floor(s);
}

function wrapCoord(value: number, span: number): number {
  const half = span * 0.5;
  let v = ((value + half) % span + span) % span - half;
  if (v < -half) v += span;
  return v;
}

/**
 * Generates an organic tapering, slightly fluted 3D wooden tube along a CatmullRomCurve3.
 * Used for curving ancient trunks, gnarled buttress roots, crooked boughs, and twigs.
 */
function createOrganicBranchGeometry(
  curve: THREE.CatmullRomCurve3,
  tubularSegs: number,
  radialSegs: number,
  rStart: number,
  rEnd: number,
  fluteStrength = 0.0,
  fluteLobes = 5
): THREE.BufferGeometry {
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    const center = curve.getPointAt(t);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    // Natural organic flare near base (t < 0.2) + smooth exponential taper
    const rootFlare = t < 0.22 ? 1 + Math.pow((0.22 - t) / 0.22, 1.8) * fluteStrength * 1.45 : 1;
    const baseRadius = THREE.MathUtils.lerp(rStart, rEnd, Math.pow(t, 0.85)) * rootFlare;

    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const theta = u * Math.PI * 2;
      // Fluted root buttresses & gnarled bark irregularity
      const flute =
        fluteStrength > 0
          ? 1 +
            Math.sin(theta * fluteLobes + t * 2.5) * fluteStrength * (1 - t * 0.85) * 0.35 +
            Math.cos(theta * (fluteLobes + 2) - t * 4.0) * fluteStrength * 0.1
          : 1;
      const r = baseRadius * flute;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const vx = center.x + r * (cosT * N.x + sinT * B.x);
      const vy = center.y + r * (cosT * N.y + sinT * B.y);
      const vz = center.z + r * (cosT * N.z + sinT * B.z);
      positions.push(vx, vy, vz);
      uvs.push(u * 2, t * 4);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, b, d, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates an organic mossy weathered boulder by displacing an icosahedron with 3D trigonometric rock facets.
 */
function createWeatheredBoulderGeo(radius: number, seed: number): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(radius, 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const n =
      Math.sin(x * 2.7 + seed) * Math.cos(y * 2.3 - seed) * 0.22 +
      Math.sin(z * 3.9 + y * 1.8 + seed * 2) * 0.14;
    const flattenBottom = y < -radius * 0.3 ? 0.55 : 1.0;
    pos.setXYZ(i, x * (1 + n), y * (1 + n * 0.7) * flattenBottom, z * (1 + n));
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates an arched curved botanical fern frond plane (real 3D parabolic droop!).
 */
function createCurvedFernFrondGeo(length: number, width: number): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(width, length, 2, 6);
  // Shift base to y = 0, then arch gracefully forward (+Z) and upward (+Y)
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const t = (pos.getY(i) + length * 0.5) / length; // 0 at stem base -> 1 at tip
    const archY = Math.sin(t * Math.PI * 0.68) * length * 0.76;
    const archZ = t * length * 0.88;
    const cup = Math.abs(x) * 0.18;
    pos.setXYZ(i, x, archY + cup, archZ);
  }
  geo.computeVertexNormals();
  return geo;
}

export class ForestWorld {
  public readonly group = new THREE.Group();
  private readonly textures: ProceduralTextureSet;
  private readonly parallaxItems: ParallaxItem[] = [];

  // Sky & atmosphere
  private skyMat!: THREE.ShaderMaterial;
  private moonGroup!: THREE.Group;
  private moonMesh!: THREE.Mesh;
  private moonHalo!: THREE.Sprite;
  private starsPoints!: THREE.Points;
  private starsMat!: THREE.PointsMaterial;
  private firefliesPoints!: THREE.Points;
  private firefliesBasePos!: Float32Array;
  private mistSprites: { sprite: THREE.Sprite; baseX: number; speed: number }[] = [];
  private godRayMeshes: THREE.Mesh[] = [];
  private pondMat!: THREE.MeshStandardMaterial;

  // Lighting
  public readonly ambientLight: THREE.HemisphereLight;
  public readonly moonLight: THREE.DirectionalLight;
  public readonly rimLight: THREE.DirectionalLight;
  public readonly clearingFillLight: THREE.PointLight;
  public readonly flashLight: THREE.DirectionalLight;
  private readonly scene: THREE.Scene;

  // Storm lightning
  private lightningBoltGroup = new THREE.Group();
  private lightningFlashIntensity = 0;

  // Victory fireworks
  private fireworkBursts: FireworkBurst[] = [];

  // Ground material & grass instancing
  private groundMat!: THREE.MeshStandardMaterial;
  private grassInstanced!: THREE.InstancedMesh;
  private grassBaseTransforms: { x: number; z: number; scale: number; rotY: number; phase: number }[] = [];
  private dummy = new THREE.Object3D();

  // Lighting interpolation targets
  private curSkyTop = new THREE.Color(0x3b4858);
  private curSkyHorizon = new THREE.Color(0x7a7e82);
  private curFogColor = new THREE.Color(0x5c646a);
  private curFogDensity = 0.015;
  private curAmbient = 0.9;
  private curMoonIntensity = 1.55;
  private curMoonColor = new THREE.Color(0xdce7f5);
  private curGroundTint = new THREE.Color(0x354d2b);
  private isVictorySky = false;

  // Blood splatters on ground
  private bloodDecals: THREE.Mesh[] = [];

  constructor(scene: THREE.Scene, textures: ProceduralTextureSet, highQuality: boolean) {
    this.scene = scene;
    this.textures = textures;

    // Cinematic 4-point forest moonlight rig
    this.ambientLight = new THREE.HemisphereLight(0x9ab8e0, 0x1d2d1b, 0.95);
    scene.add(this.ambientLight);

    this.moonLight = new THREE.DirectionalLight(0xe4eeff, 1.8);
    this.moonLight.position.set(-14, 24, 14);
    this.moonLight.castShadow = true;
    const shadowSize = highQuality ? 2048 : 1024;
    this.moonLight.shadow.mapSize.set(shadowSize, shadowSize);
    this.moonLight.shadow.camera.near = 2;
    this.moonLight.shadow.camera.far = 70;
    this.moonLight.shadow.camera.left = -24;
    this.moonLight.shadow.camera.right = 24;
    this.moonLight.shadow.camera.top = 20;
    this.moonLight.shadow.camera.bottom = -8;
    this.moonLight.shadow.bias = -0.0004;
    scene.add(this.moonLight);

    // Cool silver-blue moonlight rim catching silhouettes, bark furrows & archer shoulders
    this.rimLight = new THREE.DirectionalLight(0x76a2e0, 0.72);
    this.rimLight.position.set(16, 12, -16);
    scene.add(this.rimLight);

    // Subtle localized clearing fill light so the hero archer & approaching beasts read crisply in 3D
    this.clearingFillLight = new THREE.PointLight(0xbcd6ff, 1.65, 22, 1.5);
    this.clearingFillLight.position.set(0, 4.2, 5.8);
    scene.add(this.clearingFillLight);

    this.flashLight = new THREE.DirectionalLight(0xffffff, 0);
    this.flashLight.position.set(0, 26, 16);
    scene.add(this.flashLight);

    scene.fog = new THREE.FogExp2(0x5c646a, 0.015);
    scene.add(this.group);
    scene.add(this.lightningBoltGroup);

    this.buildSkyAndMoon();
    this.buildStars();
    this.buildGroundAndGrass(highQuality);
    this.buildFarMountains();
    this.buildMidBackgroundWoods();
    this.buildMidgroundLandmarks();
    this.buildForegroundFraming();
    this.buildVolumetricGodRays();
    this.buildAtmosphereParticles(highQuality);
  }

  private buildSkyAndMoon(): void {
    const skyGeo = new THREE.SphereGeometry(125, 32, 20);
    this.skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        uTopColor: { value: new THREE.Color(0x3b4858) },
        uHorizonColor: { value: new THREE.Color(0x7a7e82) },
        uFlash: { value: 0.0 },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uTopColor;
        uniform vec3 uHorizonColor;
        uniform float uFlash;
        varying vec3 vWorldPos;
        void main() {
          float h = clamp((vWorldPos.y + 8.0) / 56.0, 0.0, 1.0);
          vec3 col = mix(uHorizonColor, uTopColor, pow(h, 0.62));
          // Subtle cloud band texture across dusk/night sky
          float cloud = sin(vWorldPos.x * 0.055 + vWorldPos.z * 0.02) * cos(vWorldPos.y * 0.14) * 0.04;
          col += vec3(cloud) * (1.0 - h * 0.5);
          col = mix(col, vec3(0.96, 0.99, 1.0), clamp(uFlash, 0.0, 1.0));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    const skyMesh = new THREE.Mesh(skyGeo, this.skyMat);
    this.group.add(skyMesh);

    // Cratered full moon + luminous multi-layered atmospheric halo
    this.moonGroup = new THREE.Group();
    const moonGeo = new THREE.SphereGeometry(2.65, 32, 32);
    const moonMat = new THREE.MeshBasicMaterial({
      map: this.textures.moonMap,
      color: 0xffffff,
      fog: false,
    });
    this.moonMesh = new THREE.Mesh(moonGeo, moonMat);
    this.moonGroup.add(this.moonMesh);

    const haloMat = new THREE.SpriteMaterial({
      map: this.textures.softGlowMap,
      color: 0xd4e6ff,
      transparent: true,
      opacity: 0.62,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    this.moonHalo = new THREE.Sprite(haloMat);
    this.moonHalo.scale.set(18, 18, 1);
    this.moonGroup.add(this.moonHalo);

    this.moonGroup.position.set(-16, 16.5, -52);
    this.group.add(this.moonGroup);
  }

  private buildStars(): void {
    const count = 750;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const x = (seededRand(i * 3 + 1) - 0.5) * 145;
      const y = 6 + seededRand(i * 3 + 2) * 38;
      const z = -54 - seededRand(i * 3 + 3) * 18;
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.starsMat = new THREE.PointsMaterial({
      color: 0xf0f7ff,
      size: 0.34,
      map: this.textures.softGlowMap,
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
      fog: false,
      blending: THREE.AdditiveBlending,
    });
    this.starsPoints = new THREE.Points(geo, this.starsMat);
    this.group.add(this.starsPoints);
  }

  private buildGroundAndGrass(highQuality: boolean): void {
    // Rich undulating mossy woodland floor with true normal & roughness maps
    const groundGeo = new THREE.PlaneGeometry(180, 68, 84, 28);
    const pos = groundGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const gx = pos.getX(i);
      const gy = pos.getY(i);
      const worldZ = -gy;
      const distFromPath = Math.max(0, Math.abs(worldZ) - 2.5);
      let hill = 0;
      if (worldZ < -2.5) {
        hill =
          Math.min(3.9, distFromPath * 0.145) +
          Math.sin(gx * 0.13) * 0.72 * Math.min(1, distFromPath / 8) +
          Math.cos(gx * 0.29 + worldZ * 0.22) * 0.28 * Math.min(1, distFromPath / 5);
      } else if (worldZ > 2.8) {
        hill = Math.sin(gx * 0.24) * 0.24;
      }
      pos.setZ(i, hill);
    }
    groundGeo.computeVertexNormals();

    this.groundMat = new THREE.MeshStandardMaterial({
      map: this.textures.groundMap,
      normalMap: this.textures.groundNormal,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughnessMap: this.textures.groundRoughness,
      roughness: 0.9,
      metalness: 0.06,
      color: 0xaec69c,
    });
    const groundMesh = new THREE.Mesh(groundGeo, this.groundMat);
    groundMesh.rotation.x = -Math.PI / 2;
    groundMesh.position.set(0, 0, -14);
    groundMesh.receiveShadow = true;
    this.group.add(groundMesh);

    // Instanced swaying 3D organic curved grass tufts
    const bladeCount = highQuality ? 1100 : 540;
    const tuftGeo = this.createGrassTuftGeometry();
    const bladeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.76,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    this.grassInstanced = new THREE.InstancedMesh(tuftGeo, bladeMat, bladeCount);
    this.grassInstanced.receiveShadow = true;

    for (let i = 0; i < bladeCount; i++) {
      const x = (seededRand(i * 7 + 11) - 0.5) * 48;
      const front = i % 3 === 0;
      const z = front
        ? 1.7 + seededRand(i * 7 + 12) * 3.4
        : -1.5 - seededRand(i * 7 + 12) * 6.5;
      const scale = 0.68 + seededRand(i * 7 + 13) * 1.15;
      const rotY = seededRand(i * 7 + 14) * Math.PI * 2;
      const phase = seededRand(i * 7 + 15) * Math.PI * 2;
      this.grassBaseTransforms.push({ x, z, scale, rotY, phase });
    }
    this.group.add(this.grassInstanced);
  }

  private createGrassTuftGeometry(): THREE.BufferGeometry {
    const positions: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    const blades = 5;
    let vOffset = 0;

    for (let b = 0; b < blades; b++) {
      const ang = (b / blades) * Math.PI * 2 + seededRand(b * 13) * 0.5;
      const cosA = Math.cos(ang);
      const sinA = Math.sin(ang);
      const height = 0.52 + seededRand(b * 17) * 0.44;
      const lean = 0.24 + seededRand(b * 23) * 0.24;
      const baseW = 0.052;

      const segs = 3;
      for (let s = 0; s <= segs; s++) {
        const t = s / segs;
        const w = baseW * (1 - t * 0.92);
        const y = t * height;
        const arch = t * t * lean;
        const cx = cosA * arch;
        const cz = sinA * arch;
        const px = -sinA * w;
        const pz = cosA * w;

        const r = 0.1 + t * 0.15;
        const g = 0.21 + t * 0.36;
        const bl = 0.08 + t * 0.11;

        positions.push(cx - px, y, cz - pz, cx + px, y, cz + pz);
        colors.push(r, g, bl, r, g, bl);

        if (s < segs) {
          const row = vOffset + s * 2;
          indices.push(row, row + 1, row + 2, row + 1, row + 3, row + 2);
        }
      }
      vOffset += (segs + 1) * 2;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  /**
   * Builds an AAA sculpted ancient forest oak with fluted buttress roots, organic curving trunk,
   * multi-level recursive crooked boughs, fine gnarled limbs, and botanical oak-leaf canopy clusters.
   */
  private createRealisticTree(
    seed: number,
    scale: number,
    isForeground: boolean,
    isDead = false
  ): THREE.Group {
    const tree = new THREE.Group();
    const barkMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      normalMap: this.textures.barkNormal,
      normalScale: new THREE.Vector2(isForeground ? 2.2 : 1.5, isForeground ? 2.2 : 1.5),
      roughnessMap: this.textures.barkRoughness,
      roughness: 0.9,
      metalness: 0.04,
      color: isForeground ? 0x625042 : isDead ? 0x5c534a : 0x7a6654,
    });

    const trunkH = (isForeground ? 14.8 : 10.6) * scale;
    const baseR = (isForeground ? 0.66 : 0.48) * scale;
    const topR = baseR * 0.28;

    // 1. Organic S-curved fluted trunk
    const leanX = (seededRand(seed + 1) - 0.5) * 1.15 * scale;
    const leanZ = (seededRand(seed + 2) - 0.5) * 0.65 * scale;
    const trunkCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, -0.35, 0),
      new THREE.Vector3(leanX * 0.35, trunkH * 0.3, leanZ * 0.35),
      new THREE.Vector3(leanX * 0.85, trunkH * 0.65, leanZ * 0.7),
      new THREE.Vector3(leanX * 0.65, trunkH, leanZ * 0.95),
    ]);
    const trunkGeo = createOrganicBranchGeometry(trunkCurve, 12, 12, baseR, topR, 0.55, 5);
    const trunkMesh = new THREE.Mesh(trunkGeo, barkMat);
    trunkMesh.castShadow = !isForeground;
    trunkMesh.receiveShadow = true;
    tree.add(trunkMesh);

    // 2. Gnarled buttress surface roots gripping the forest floor!
    const rootCount = isForeground ? 5 : 4;
    for (let r = 0; r < rootCount; r++) {
      const ang = (r / rootCount) * Math.PI * 2 + seededRand(seed + r * 7) * 0.55;
      const rootLen = (1.5 + seededRand(seed + r * 11) * 1.3) * scale;
      const rootCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(Math.cos(ang) * baseR * 0.45, trunkH * 0.14, Math.sin(ang) * baseR * 0.45),
        new THREE.Vector3(Math.cos(ang) * rootLen * 0.52, trunkH * 0.045, Math.sin(ang) * rootLen * 0.52),
        new THREE.Vector3(Math.cos(ang) * rootLen, -0.22, Math.sin(ang) * rootLen),
      ]);
      const rootGeo = createOrganicBranchGeometry(rootCurve, 6, 7, baseR * 0.42, baseR * 0.08, 0.25, 4);
      const rootMesh = new THREE.Mesh(rootGeo, barkMat);
      rootMesh.castShadow = !isForeground;
      rootMesh.receiveShadow = true;
      tree.add(rootMesh);
    }

    // 3. Multi-level recursive crooked boughs & sub-limbs!
    const branchTips: THREE.Vector3[] = [];
    const primaryCount = isDead ? 6 : 5;
    for (let b = 0; b < primaryCount; b++) {
      const startT = 0.48 + (b / primaryCount) * 0.44;
      const origin = trunkCurve.getPointAt(Math.min(0.95, startT));
      const azim = (b / primaryCount) * Math.PI * 2 + seededRand(seed + b * 17) * 0.85;
      const spread = (3.0 + seededRand(seed + b * 19) * 2.4) * scale;
      const rise = (1.4 + seededRand(seed + b * 23) * 1.9) * scale;

      const mid = origin.clone().add(
        new THREE.Vector3(
          Math.cos(azim) * spread * 0.52,
          rise * 0.42 + (seededRand(seed + b * 29) - 0.5) * 0.7,
          Math.sin(azim) * spread * 0.42
        )
      );
      const tip = origin.clone().add(
        new THREE.Vector3(
          Math.cos(azim + 0.22) * spread,
          rise,
          Math.sin(azim + 0.22) * spread * 0.75
        )
      );

      const bCurve = new THREE.CatmullRomCurve3([origin, mid, tip]);
      const rB = THREE.MathUtils.lerp(baseR, topR, startT) * 0.58;
      const bMesh = new THREE.Mesh(
        createOrganicBranchGeometry(bCurve, 7, 7, rB, rB * 0.22, 0.15, 3),
        barkMat
      );
      bMesh.castShadow = !isForeground;
      tree.add(bMesh);
      branchTips.push(tip, mid.clone().lerp(tip, 0.55));

      // Secondary crooked sub-branch forking off mid-bough!
      const forkAngle = azim + (b % 2 === 0 ? 0.65 : -0.65);
      const subTip = mid.clone().add(
        new THREE.Vector3(
          Math.cos(forkAngle) * spread * 0.58,
          rise * 0.65,
          Math.sin(forkAngle) * spread * 0.48
        )
      );
      const subCurve = new THREE.CatmullRomCurve3([
        mid,
        mid.clone().lerp(subTip, 0.5).add(new THREE.Vector3(0, 0.35, 0)),
        subTip,
      ]);
      const subMesh = new THREE.Mesh(
        createOrganicBranchGeometry(subCurve, 5, 6, rB * 0.52, rB * 0.1, 0, 3),
        barkMat
      );
      tree.add(subMesh);
      branchTips.push(subTip);
    }

    // 4. Dense botanical oak-leaf foliage clusters anchored at actual branch tips
    if (!isDead) {
      const foliageColors = isForeground
        ? [0x426137, 0x526e3a, 0x696832, 0x7a4f2d]
        : [0x658e52, 0x7a9e59, 0x91a35a, 0xa37c4d];

      branchTips.push(trunkCurve.getPointAt(1.0).add(new THREE.Vector3(0, 0.7 * scale, 0)));

      branchTips.forEach((tipPos, idx) => {
        const col = foliageColors[Math.floor(seededRand(seed + idx * 53) * foliageColors.length)];
        const leafMat = new THREE.MeshStandardMaterial({
          map: this.textures.foliageMap,
          color: col,
          alphaTest: 0.34,
          roughness: 0.8,
          side: THREE.DoubleSide,
        });
        const size = (3.4 + seededRand(seed + idx * 31) * 2.2) * scale;
        const cardGeo = new THREE.PlaneGeometry(size, size * 0.9);

        const c1 = new THREE.Mesh(cardGeo, leafMat);
        c1.position.copy(tipPos);
        c1.rotation.set(
          (seededRand(seed + idx * 61) - 0.5) * 0.45,
          (seededRand(seed + idx * 67) - 0.5) * 0.7,
          seededRand(seed + idx * 71) * Math.PI * 2
        );
        c1.castShadow = !isForeground;
        tree.add(c1);

        const c2 = new THREE.Mesh(cardGeo, leafMat);
        c2.position.copy(tipPos);
        c2.rotation.set(
          0.4 + (seededRand(seed + idx * 73) - 0.5) * 0.35,
          Math.PI * 0.48 + (seededRand(seed + idx * 79) - 0.5) * 0.5,
          seededRand(seed + idx * 83) * Math.PI * 2
        );
        tree.add(c2);
      });
    }

    return tree;
  }

  /**
   * Builds a lush 3D woodland fern cluster of 7 gracefully arched pinnate fronds.
   */
  private createWoodlandFern(seed: number, scale: number): THREE.Group {
    const fern = new THREE.Group();
    const fernMat = new THREE.MeshStandardMaterial({
      map: this.textures.fernMap,
      color: 0x99c47c,
      alphaTest: 0.32,
      roughness: 0.74,
      side: THREE.DoubleSide,
    });
    const frondCount = 7;
    for (let i = 0; i < frondCount; i++) {
      const len = (1.15 + seededRand(seed + i * 11) * 0.65) * scale;
      const wid = (0.48 + seededRand(seed + i * 13) * 0.22) * scale;
      const fGeo = createCurvedFernFrondGeo(len, wid);
      const frond = new THREE.Mesh(fGeo, fernMat);
      frond.rotation.y = (i / frondCount) * Math.PI * 2 + seededRand(seed + i * 17) * 0.4;
      frond.rotation.x = 0.08 + seededRand(seed + i * 19) * 0.25;
      frond.castShadow = true;
      frond.receiveShadow = true;
      fern.add(frond);
    }
    return fern;
  }

  private buildFarMountains(): void {
    // Organic jagged distant forested ridge silhouettes (slowest parallax 0.18x)
    const ridgeMat = new THREE.MeshStandardMaterial({
      color: 0x18252b,
      roughness: 0.96,
    });
    const span = WORLD_WIDTH * 1.15;
    for (let i = 0; i < 18; i++) {
      const bx = (i / 18 - 0.5) * span;
      const r = 9 + seededRand(i * 13 + 7) * 11;
      const geo = createWeatheredBoulderGeo(r, i * 29 + 3);
      const hill = new THREE.Mesh(geo, ridgeMat);
      hill.position.set(bx, 1.5, -38 - seededRand(i * 17) * 7);
      hill.scale.set(1.9, 0.95 + seededRand(i * 19) * 0.65, 0.38);
      this.group.add(hill);
      this.parallaxItems.push({
        object: hill,
        baseX: bx,
        parallax: 0.18,
        wrapSpan: span,
        swayPhase: 0,
        swayAmp: 0,
      });
    }
  }

  private buildMidBackgroundWoods(): void {
    // Sculpted ancient woodland oaks & gnarled dead snags along rolling hills (parallax 0.42..0.55x)
    const span = WORLD_WIDTH;
    const count = 24;
    for (let i = 0; i < count; i++) {
      const bx = (i / count - 0.5) * span + (seededRand(i * 31) - 0.5) * 3.0;
      const scale = 0.75 + seededRand(i * 37) * 0.52;
      const isDead = i % 6 === 0;
      const tree = this.createRealisticTree(i * 19 + 5, scale, false, isDead);
      const z = -11.5 - seededRand(i * 43) * 13;
      const y = Math.max(0, (-z - 7.5) * 0.11);
      tree.position.set(bx, y, z);
      this.group.add(tree);
      this.parallaxItems.push({
        object: tree,
        baseX: bx,
        parallax: 0.44 + (z + 24) * 0.012,
        wrapSpan: span,
        swayPhase: seededRand(i * 59) * Math.PI * 2,
        swayAmp: 0.007,
      });
    }
  }

  private buildMidgroundLandmarks(): void {
    // Faithful AAA 3D recreations of every iconic C64 Forbidden Forest landmark + rich woodland undergrowth!
    const span = WORLD_WIDTH;
    const rockMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      normalMap: this.textures.barkNormal,
      normalScale: new THREE.Vector2(1.4, 1.4),
      color: 0x4b534d,
      roughness: 0.88,
    });

    // 1. Shimmering Moonlit Pond with lily pads, cattails, and mossy rocks
    const pondGroup = new THREE.Group();
    const pondGeo = new THREE.CircleGeometry(4.0, 32);
    this.pondMat = new THREE.MeshStandardMaterial({
      color: 0x1a5498,
      emissive: 0x0b2242,
      emissiveIntensity: 0.4,
      roughness: 0.08,
      metalness: 0.78,
      normalMap: this.textures.waterNormal,
      normalScale: new THREE.Vector2(0.55, 0.55),
    });
    const pondWater = new THREE.Mesh(pondGeo, this.pondMat);
    pondWater.rotation.x = -Math.PI / 2;
    pondWater.scale.set(1.58, 0.72, 1);
    pondWater.position.y = 0.06;
    pondGroup.add(pondWater);

    for (let r = 0; r < 16; r++) {
      const a = (r / 16) * Math.PI * 2;
      const rock = new THREE.Mesh(
        createWeatheredBoulderGeo(0.45 + seededRand(r * 9) * 0.42, r * 17),
        rockMat
      );
      rock.position.set(Math.cos(a) * 5.9, 0.16, Math.sin(a) * 2.7);
      rock.scale.set(1.3, 0.62, 1.0);
      rock.castShadow = true;
      rock.receiveShadow = true;
      pondGroup.add(rock);
    }
    // Cattail reeds on pond edge
    const reedMat = new THREE.MeshStandardMaterial({ color: 0x355c27, roughness: 0.8 });
    const headMat = new THREE.MeshStandardMaterial({ color: 0x4a2c17, roughness: 0.9 });
    for (let c = 0; c < 10; c++) {
      const rx = -5.4 + c * 0.32 + (c > 4 ? 8.2 : 0);
      const rz = -1.2 + seededRand(c * 31) * 2.2;
      const stalk = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.035, 1.45, 5), reedMat);
      stalk.position.set(rx, 0.72, rz);
      stalk.rotation.z = (seededRand(c * 37) - 0.5) * 0.25;
      pondGroup.add(stalk);
      const cattail = new THREE.Mesh(new THREE.CapsuleGeometry(0.055, 0.22, 4, 6), headMat);
      cattail.position.set(rx, 1.32, rz);
      pondGroup.add(cattail);
    }

    pondGroup.position.set(-18, 0.02, -5.8);
    this.group.add(pondGroup);
    this.parallaxItems.push({
      object: pondGroup,
      baseX: -18,
      parallax: 0.78,
      wrapSpan: span,
      swayPhase: 0,
      swayAmp: 0,
    });

    // 2. Iconic Four-Posted Ancient Timber Shrine (carved red-brown timber pillars + mortised lintel + hanging lantern!)
    const shrineGroup = new THREE.Group();
    const postMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      normalMap: this.textures.barkNormal,
      normalScale: new THREE.Vector2(1.8, 1.8),
      color: 0x8d3a26,
      roughness: 0.84,
    });
    const lintelMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      normalMap: this.textures.barkNormal,
      color: 0x261f1a,
      roughness: 0.9,
    });
    const postXs = [-2.25, -0.78, 0.78, 2.25];
    for (let idx = 0; idx < postXs.length; idx++) {
      const px = postXs[idx];
      const pCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(px, 0, 0),
        new THREE.Vector3(px + (idx % 2 === 0 ? 0.06 : -0.06), 2.0, 0),
        new THREE.Vector3(px, 3.9, 0),
      ]);
      const post = new THREE.Mesh(
        createOrganicBranchGeometry(pCurve, 6, 8, 0.27, 0.2, 0.25, 4),
        postMat
      );
      post.castShadow = true;
      post.receiveShadow = true;
      shrineGroup.add(post);

      // Stone plinth under each timber pillar
      const plinth = new THREE.Mesh(createWeatheredBoulderGeo(0.45, idx * 41), rockMat);
      plinth.position.set(px, 0.16, 0);
      plinth.scale.set(1.1, 0.45, 1.1);
      shrineGroup.add(plinth);
    }
    const lintel = new THREE.Mesh(new THREE.BoxGeometry(5.8, 0.58, 0.95), lintelMat);
    lintel.position.set(0, 3.92, 0);
    lintel.castShadow = true;
    shrineGroup.add(lintel);

    const roofCap = new THREE.Mesh(new THREE.BoxGeometry(6.3, 0.26, 1.38), lintelMat);
    roofCap.position.set(0, 4.3, 0);
    shrineGroup.add(roofCap);

    // Subtle eerie amber brazier glow inside shrine
    const emberMat = new THREE.MeshBasicMaterial({ color: 0xff9a3c });
    const ember = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 8), emberMat);
    ember.position.set(0, 3.35, 0.15);
    shrineGroup.add(ember);
    const shrineGlow = new THREE.PointLight(0xff8a30, 1.4, 9);
    shrineGlow.position.set(0, 3.25, 0.35);
    shrineGroup.add(shrineGlow);

    shrineGroup.position.set(22, 0, -6.5);
    this.group.add(shrineGroup);
    this.parallaxItems.push({
      object: shrineGroup,
      baseX: 22,
      parallax: 0.78,
      wrapSpan: span,
      swayPhase: 0,
      swayAmp: 0,
    });

    // 3. Sculpted Fallen Hollow Giant Oak Log with shelf fungi & ferns!
    const logGroup = new THREE.Group();
    const logMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      normalMap: this.textures.barkNormal,
      normalScale: new THREE.Vector2(2.0, 2.0),
      color: 0x4f3d30,
      roughness: 0.9,
    });
    const logCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-3.3, 0.62, 0.15),
      new THREE.Vector3(-0.9, 0.78, -0.1),
      new THREE.Vector3(1.6, 0.68, 0.08),
      new THREE.Vector3(3.4, 0.5, -0.12),
    ]);
    const logMesh = new THREE.Mesh(
      createOrganicBranchGeometry(logCurve, 12, 10, 0.82, 0.56, 0.4, 5),
      logMat
    );
    logMesh.castShadow = true;
    logMesh.receiveShadow = true;
    logGroup.add(logMesh);

    // Broken gnarled branch stub
    const stubCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.8, 0.92, -0.1),
      new THREE.Vector3(1.45, 1.65, -0.25),
      new THREE.Vector3(1.9, 2.1, -0.1),
    ]);
    const stub = new THREE.Mesh(
      createOrganicBranchGeometry(stubCurve, 6, 7, 0.34, 0.12, 0.2, 4),
      logMat
    );
    logGroup.add(stub);

    // Woodland shelf mushrooms growing on the fallen log!
    const fungiMat = new THREE.MeshStandardMaterial({
      color: 0xc29e68,
      emissive: 0x1a2614,
      roughness: 0.65,
    });
    for (let f = 0; f < 5; f++) {
      const shroom = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.08, 0.08, 8), fungiMat);
      shroom.scale.set(1.2, 1, 0.7);
      shroom.position.set(-1.8 + f * 0.65, 0.78 + (f % 2) * 0.2, 0.65);
      logGroup.add(shroom);
    }
    const logFern = this.createWoodlandFern(901, 0.95);
    logFern.position.set(-2.5, 0.05, 0.85);
    logGroup.add(logFern);

    logGroup.position.set(4, 0, -5.2);
    this.group.add(logGroup);
    this.parallaxItems.push({
      object: logGroup,
      baseX: 4,
      parallax: 0.78,
      wrapSpan: span,
      swayPhase: 0,
      swayAmp: 0,
    });

    // 4. Rich Midground Woodland Undergrowth: Ferns, Mossy Boulders, Leafy Shrubs & Gnarled Stumps!
    const bushLeafMat = new THREE.MeshStandardMaterial({
      map: this.textures.foliageMap,
      color: 0x628c4d,
      alphaTest: 0.34,
      roughness: 0.82,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 28; i++) {
      const bx = (i / 28 - 0.5) * span + (seededRand(i * 67) - 0.5) * 2.5;
      const cluster = new THREE.Group();

      if (i % 3 === 0) {
        // Sculpted 3D Woodland Fern Cluster
        const fern = this.createWoodlandFern(i * 41, 0.9 + seededRand(i * 43) * 0.55);
        cluster.add(fern);
      } else {
        // Layered botanical shrub + weathered mossy stone
        const cards = 4 + Math.floor(seededRand(i * 71) * 3);
        for (let p = 0; p < cards; p++) {
          const w = 1.7 + seededRand(i * 73 + p) * 1.3;
          const h = 1.35 + seededRand(i * 75 + p) * 0.85;
          const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), bushLeafMat);
          m.position.set((p - cards * 0.5) * 0.45, h * 0.44, (seededRand(i * 79 + p) - 0.5) * 0.65);
          m.rotation.set(
            -0.12 + (seededRand(i * 81 + p) - 0.5) * 0.3,
            (seededRand(i * 85 + p) - 0.5) * 1.1,
            (seededRand(i * 87 + p) - 0.5) * 0.45
          );
          m.castShadow = true;
          cluster.add(m);
        }
      }

      if (i % 4 === 1) {
        const boulder = new THREE.Mesh(
          createWeatheredBoulderGeo(0.62 + seededRand(i * 91) * 0.55, i * 97),
          rockMat
        );
        boulder.position.set(0.85, 0.32, 0.4);
        boulder.scale.set(1.25, 0.72, 1.0);
        boulder.castShadow = true;
        boulder.receiveShadow = true;
        cluster.add(boulder);
      }

      cluster.position.set(bx, 0, -3.6 - seededRand(i * 83) * 4.4);
      this.group.add(cluster);
      this.parallaxItems.push({
        object: cluster,
        baseX: bx,
        parallax: 0.78,
        wrapSpan: span,
        swayPhase: seededRand(i * 89) * Math.PI * 2,
        swayAmp: 0.014,
      });
    }
  }

  private buildForegroundFraming(): void {
    // Sculpted ancient foreground oaks + foreground woodland ferns (1.38x parallax!)
    // Even count with half-step offset guarantees symmetric left/right framing at worldX = 0!
    const span = WORLD_WIDTH * 0.9;
    const fgCount = 8;
    for (let i = 0; i < fgCount; i++) {
      const bx = ((i + 0.5) / fgCount - 0.5) * span;
      const scale = 1.02 + seededRand(i * 101) * 0.32;
      const fgTree = this.createRealisticTree(i * 113 + 7, scale, true, false);
      fgTree.position.set(bx, -0.3, 5.4 + seededRand(i * 107) * 1.4);
      this.group.add(fgTree);
      this.parallaxItems.push({
        object: fgTree,
        baseX: bx,
        parallax: 1.38,
        wrapSpan: span,
        swayPhase: seededRand(i * 109) * Math.PI * 2,
        swayAmp: 0.005,
      });

      // Add sculpted foreground ferns near tree roots
      const fgFern = this.createWoodlandFern(i * 211 + 3, 1.05);
      fgFern.position.set(bx + 1.8, -0.1, 4.4);
      this.group.add(fgFern);
      this.parallaxItems.push({
        object: fgFern,
        baseX: bx + 1.8,
        parallax: 1.26,
        wrapSpan: span,
        swayPhase: seededRand(i * 223) * Math.PI * 2,
        swayAmp: 0.022,
      });
    }
  }

  private buildVolumetricGodRays(): void {
    // Soft diagonal volumetric moonlight shafts streaming down from the upper-left moon through canopy gaps!
    const rayMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uColor: { value: new THREE.Color(0x9ec5ff) },
        uOpacity: { value: 0.085 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uOpacity;
        varying vec2 vUv;
        void main() {
          float horiz = sin(vUv.x * 3.14159);
          float vert = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.15, vUv.y);
          float alpha = pow(horiz, 2.2) * vert * uOpacity;
          gl_FragColor = vec4(uColor, alpha);
        }
      `,
    });

    const rayConfigs = [
      { x: -7.5, z: -6.5, w: 5.5, h: 20 },
      { x: 1.2, z: -8.0, w: 6.2, h: 21 },
      { x: 9.4, z: -7.2, w: 4.8, h: 19 },
    ];
    for (const rc of rayConfigs) {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(rc.w, rc.h), rayMat.clone());
      mesh.position.set(rc.x, 8.6, rc.z);
      mesh.rotation.z = -0.34; // Slanted from upper-left moon!
      this.group.add(mesh);
      this.godRayMeshes.push(mesh);
    }
  }

  private buildAtmosphereParticles(highQuality: boolean): void {
    const mistCount = highQuality ? 12 : 6;
    for (let i = 0; i < mistCount; i++) {
      const mat = new THREE.SpriteMaterial({
        map: this.textures.mistMap,
        color: 0xb6cce2,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      const baseX = (i / mistCount - 0.5) * 44;
      sprite.position.set(baseX, 1.35 + seededRand(i * 131) * 2.1, -3 - seededRand(i * 137) * 10);
      sprite.scale.set(16 + seededRand(i * 139) * 8, 5.2 + seededRand(i * 149) * 2.4, 1);
      this.group.add(sprite);
      this.mistSprites.push({
        sprite,
        baseX,
        speed: 0.22 + seededRand(i * 151) * 0.25,
      });
    }

    const ffCount = highQuality ? 95 : 48;
    this.firefliesBasePos = new Float32Array(ffCount * 3);
    const ffPos = new Float32Array(ffCount * 3);
    for (let i = 0; i < ffCount; i++) {
      const x = (seededRand(i * 163) - 0.5) * 34;
      const y = 0.5 + seededRand(i * 167) * 8.5;
      const z = -9 + seededRand(i * 173) * 13;
      this.firefliesBasePos[i * 3] = x;
      this.firefliesBasePos[i * 3 + 1] = y;
      this.firefliesBasePos[i * 3 + 2] = z;
      ffPos[i * 3] = x;
      ffPos[i * 3 + 1] = y;
      ffPos[i * 3 + 2] = z;
    }
    const ffGeo = new THREE.BufferGeometry();
    ffGeo.setAttribute('position', new THREE.BufferAttribute(ffPos, 3));
    const ffMat = new THREE.PointsMaterial({
      map: this.textures.softGlowMap,
      color: 0xe6ff9e,
      size: 0.36,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.firefliesPoints = new THREE.Points(ffGeo, ffMat);
    this.group.add(this.firefliesPoints);
  }

  public addBloodSplatter(worldOffsetX: number): void {
    const geo = new THREE.CircleGeometry(0.45 + Math.random() * 0.45, 14);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x7c0808,
      roughness: 0.2,
      metalness: 0.15,
      transparent: true,
      opacity: 0.88,
    });
    const decal = new THREE.Mesh(geo, mat);
    decal.rotation.x = -Math.PI / 2;
    decal.position.set(worldOffsetX, 0.045, (Math.random() - 0.5) * 0.8);
    this.group.add(decal);
    this.bloodDecals.push(decal);
    if (this.bloodDecals.length > 18) {
      const oldest = this.bloodDecals.shift()!;
      this.group.remove(oldest);
      oldest.geometry.dispose();
      (oldest.material as THREE.Material).dispose();
    }
  }

  public clearBloodDecals(): void {
    for (const d of this.bloodDecals) {
      this.group.remove(d);
      d.geometry.dispose();
      (d.material as THREE.Material).dispose();
    }
    this.bloodDecals = [];
  }

  public triggerLightningBolt(strikeX: number): void {
    this.lightningFlashIntensity = 1.0;

    while (this.lightningBoltGroup.children.length > 0) {
      const child = this.lightningBoltGroup.children[0] as THREE.Mesh;
      this.lightningBoltGroup.remove(child);
      child.geometry.dispose();
      (child.material as THREE.Material).dispose();
    }

    // Thick glowing 3D volumetric lightning bolt + side forks (triggers UnrealBloom!)
    const points: THREE.Vector3[] = [];
    let curX = strikeX + (Math.random() - 0.5) * 4;
    let curY = 24;
    const z = -14;
    points.push(new THREE.Vector3(curX, curY, z));
    const segments = 12;
    for (let i = 1; i <= segments; i++) {
      curX += (Math.random() - 0.5) * 2.8;
      curY -= 24 / segments;
      points.push(new THREE.Vector3(curX, curY, z));
    }

    const boltCurve = new THREE.CatmullRomCurve3(points);
    const boltGeo = new THREE.TubeGeometry(boltCurve, 28, 0.14, 6, false);
    const boltMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.lightningBoltGroup.add(new THREE.Mesh(boltGeo, boltMat));

    const forkStart = points[4];
    const forkCurve = new THREE.CatmullRomCurve3([
      forkStart.clone(),
      forkStart.clone().add(new THREE.Vector3(2.4, -3.2, 0)),
      forkStart.clone().add(new THREE.Vector3(3.8, -6.5, 0)),
    ]);
    this.lightningBoltGroup.add(
      new THREE.Mesh(
        new THREE.TubeGeometry(forkCurve, 10, 0.075, 5, false),
        new THREE.MeshBasicMaterial({ color: 0xdbeafe })
      )
    );
  }

  public getLightningFlash(): number {
    return this.lightningFlashIntensity;
  }

  public spawnFirework(): void {
    const count = 56;
    const cx = (Math.random() - 0.5) * 22;
    const cy = 6.5 + Math.random() * 6.5;
    const cz = -12 - Math.random() * 8;
    const positions = new Float32Array(count * 3);
    const velocities = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      positions[i * 3] = cx;
      positions[i * 3 + 1] = cy;
      positions[i * 3 + 2] = cz;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const speed = 3.5 + Math.random() * 6.4;
      velocities[i * 3] = Math.sin(phi) * Math.cos(theta) * speed;
      velocities[i * 3 + 1] = Math.cos(phi) * speed;
      velocities[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * speed * 0.4;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const colors = [0xffe95c, 0xfff59d, 0xffb74d, 0xffffff, 0x80f2ff];
    const mat = new THREE.PointsMaterial({
      color: colors[Math.floor(Math.random() * colors.length)],
      size: 0.62,
      map: this.textures.softGlowMap,
      transparent: true,
      opacity: 1,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    const points = new THREE.Points(geo, mat);
    this.group.add(points);
    this.fireworkBursts.push({ points, velocities, age: 0, maxAge: 1.55 });
  }

  public setVictorySky(active: boolean): void {
    this.isVictorySky = active;
  }

  public update(dt: number, elapsed: number, worldX: number, stage: StageDefinition): void {
    // 1. Update parallax layers smoothly around player worldX
    for (const item of this.parallaxItems) {
      const rx = wrapCoord(item.baseX - worldX * item.parallax, item.wrapSpan);
      item.object.position.x = rx;
      if (item.swayAmp > 0) {
        item.object.rotation.z = Math.sin(elapsed * 1.15 + item.swayPhase) * item.swayAmp;
      }
    }

    // 2. Scroll ground textures seamlessly with worldX (1.0x)
    const groundOffX = (worldX / 180) * 22;
    this.textures.groundMap.offset.x = groundOffX;
    this.textures.groundNormal.offset.x = groundOffX;
    this.textures.groundRoughness.offset.x = groundOffX;

    // 3. Animate pond water normal ripples
    this.textures.waterNormal.offset.x = elapsed * 0.035;
    this.textures.waterNormal.offset.y = Math.sin(elapsed * 0.45) * 0.04;

    // 4. Update instanced grass scrolling & wind sway
    for (let i = 0; i < this.grassBaseTransforms.length; i++) {
      const g = this.grassBaseTransforms[i];
      const gx = wrapCoord(g.x - worldX * (g.z > 0 ? 1.12 : 0.96), 48);
      this.dummy.position.set(gx, 0, g.z);
      const sway = Math.sin(elapsed * 2.2 + g.phase + gx * 0.4) * 0.14;
      this.dummy.rotation.set(sway * 0.6, g.rotY, sway);
      this.dummy.scale.set(g.scale, g.scale, g.scale);
      this.dummy.updateMatrix();
      this.grassInstanced.setMatrixAt(i, this.dummy.matrix);
    }
    this.grassInstanced.instanceMatrix.needsUpdate = true;

    // 5. Drifting mist, volumetric god-rays, and fireflies
    for (const m of this.mistSprites) {
      const mx = wrapCoord(m.baseX - worldX * 0.65 + elapsed * m.speed, 44);
      m.sprite.position.x = mx;
      (m.sprite.material as THREE.SpriteMaterial).opacity = stage.isStorm
        ? 0.05 + this.lightningFlashIntensity * 0.35
        : this.isVictorySky
        ? 0.06
        : 0.22;
    }

    for (let r = 0; r < this.godRayMeshes.length; r++) {
      const ray = this.godRayMeshes[r];
      const mat = ray.material as THREE.ShaderMaterial;
      const baseOp = stage.isStorm
        ? this.lightningFlashIntensity * 0.22
        : stage.moonVisible && !this.isVictorySky
        ? 0.075 + Math.sin(elapsed * 0.6 + r * 2) * 0.02
        : 0.02;
      mat.uniforms.uOpacity.value = baseOp;
      ray.position.x = wrapCoord(-8 + r * 8.5 - worldX * 0.3, 30);
    }

    const ffAttr = this.firefliesPoints.geometry.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < ffAttr.count; i++) {
      const bx = this.firefliesBasePos[i * 3];
      const by = this.firefliesBasePos[i * 3 + 1];
      const bz = this.firefliesBasePos[i * 3 + 2];
      const fx = wrapCoord(bx - worldX * 0.85 + Math.sin(elapsed * 0.8 + i) * 0.9, 34);
      const fy = by + Math.cos(elapsed * 1.3 + i * 1.7) * 0.45;
      ffAttr.setXYZ(i, fx, fy, bz);
    }
    ffAttr.needsUpdate = true;
    (this.firefliesPoints.material as THREE.PointsMaterial).opacity = stage.isStorm ? 0.06 : 0.72;

    // 6. Smooth dusk -> night -> deep storm -> bright cyan victory transitions
    const lerpRate = Math.min(1, dt * 1.8);
    const targetSkyTop = new THREE.Color(this.isVictorySky ? 0x0ea5e9 : stage.skyTopHex);
    const targetSkyHorizon = new THREE.Color(this.isVictorySky ? 0x67e8f9 : stage.skyHorizonHex);
    const targetFog = new THREE.Color(this.isVictorySky ? 0x38bdf8 : stage.fogHex);
    const targetMoonColor = new THREE.Color(this.isVictorySky ? 0xfff8dc : stage.moonLightColor);
    const targetGroundTint = new THREE.Color(this.isVictorySky ? 0x56823e : stage.groundTint);

    this.curSkyTop.lerp(targetSkyTop, lerpRate);
    this.curSkyHorizon.lerp(targetSkyHorizon, lerpRate);
    this.curFogColor.lerp(targetFog, lerpRate);
    this.curMoonColor.lerp(targetMoonColor, lerpRate);
    this.curGroundTint.lerp(targetGroundTint, lerpRate);
    this.curFogDensity += ((this.isVictorySky ? 0.008 : stage.fogDensity) - this.curFogDensity) * lerpRate;
    this.curAmbient += ((this.isVictorySky ? 1.4 : stage.ambientIntensity) - this.curAmbient) * lerpRate;
    this.curMoonIntensity += ((this.isVictorySky ? 2.0 : stage.moonLightIntensity) - this.curMoonIntensity) * lerpRate;

    if (this.lightningFlashIntensity > 0) {
      this.lightningFlashIntensity = Math.max(0, this.lightningFlashIntensity - dt * 2.8);
      if (this.lightningFlashIntensity < 0.25 && this.lightningBoltGroup.children.length > 0) {
        while (this.lightningBoltGroup.children.length > 0) {
          const child = this.lightningBoltGroup.children[0] as THREE.Mesh;
          this.lightningBoltGroup.remove(child);
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
      }
    }

    const flash = this.lightningFlashIntensity;
    this.skyMat.uniforms.uTopColor.value.copy(this.curSkyTop);
    this.skyMat.uniforms.uHorizonColor.value.copy(this.curSkyHorizon);
    this.skyMat.uniforms.uFlash.value = flash * 0.92;

    const fog = this.scene.fog as THREE.FogExp2;
    fog.color.copy(this.curFogColor).lerp(new THREE.Color(0xeef6ff), flash * 0.85);
    fog.density = Math.max(0.006, this.curFogDensity * (1 - flash * 0.6));

    this.ambientLight.intensity = this.curAmbient + flash * 2.5;
    this.moonLight.intensity = this.curMoonIntensity + flash * 1.5;
    this.moonLight.color.copy(this.curMoonColor);
    this.clearingFillLight.intensity = stage.isStorm ? 0.1 + flash * 3.5 : 1.55;
    this.flashLight.intensity = flash * 4.2;

    this.groundMat.color
      .copy(this.curGroundTint)
      .multiplyScalar(2.05)
      .lerp(new THREE.Color(0xffffff), flash * 0.4);
    this.pondMat.emissiveIntensity = this.isVictorySky ? 0.6 : 0.4 + flash * 0.95;

    const targetMoonY = 3.5 + stage.moonElevation * 16.5;
    this.moonGroup.position.y += (targetMoonY - this.moonGroup.position.y) * lerpRate;
    this.moonGroup.position.x = -15 - wrapCoord(worldX * 0.04, 60) * 0.15;
    this.moonGroup.visible = stage.moonVisible && !this.isVictorySky;

    const targetStars = this.isVictorySky ? 0 : stage.starIntensity;
    this.starsMat.opacity += (targetStars - this.starsMat.opacity) * lerpRate;

    // Update victory fireworks
    for (let i = this.fireworkBursts.length - 1; i >= 0; i--) {
      const b = this.fireworkBursts[i];
      b.age += dt;
      if (b.age >= b.maxAge) {
        this.group.remove(b.points);
        b.points.geometry.dispose();
        (b.points.material as THREE.Material).dispose();
        this.fireworkBursts.splice(i, 1);
        continue;
      }
      const attr = b.points.geometry.attributes.position as THREE.BufferAttribute;
      for (let j = 0; j < attr.count; j++) {
        b.velocities[j * 3 + 1] -= 4.8 * dt;
        attr.setXYZ(
          j,
          attr.getX(j) + b.velocities[j * 3] * dt,
          attr.getY(j) + b.velocities[j * 3 + 1] * dt,
          attr.getZ(j) + b.velocities[j * 3 + 2] * dt
        );
      }
      attr.needsUpdate = true;
      (b.points.material as THREE.PointsMaterial).opacity = Math.max(0, 1 - b.age / b.maxAge);
    }
  }

  public dispose(): void {
    this.clearBloodDecals();
    for (const b of this.fireworkBursts) {
      this.group.remove(b.points);
      b.points.geometry.dispose();
      (b.points.material as THREE.Material).dispose();
    }
    this.scene.remove(this.group);
    this.scene.remove(this.lightningBoltGroup);
  }
}
