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
  private pondMat!: THREE.MeshStandardMaterial;

  // Lighting
  public readonly ambientLight: THREE.HemisphereLight;
  public readonly moonLight: THREE.DirectionalLight;
  public readonly rimLight: THREE.DirectionalLight;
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

    // Hemisphere + directional moonlight + forest rim light + lightning flash light
    this.ambientLight = new THREE.HemisphereLight(0x88a4cc, 0x1b2b18, 0.9);
    scene.add(this.ambientLight);

    this.moonLight = new THREE.DirectionalLight(0xdce7f5, 1.55);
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
    this.moonLight.shadow.bias = -0.0005;
    scene.add(this.moonLight);

    this.rimLight = new THREE.DirectionalLight(0x5e88c4, 0.45);
    this.rimLight.position.set(16, 10, -18);
    scene.add(this.rimLight);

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
    this.buildAtmosphereParticles(highQuality);
  }

  private buildSkyAndMoon(): void {
    const skyGeo = new THREE.SphereGeometry(120, 32, 20);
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
          float h = clamp((vWorldPos.y + 8.0) / 55.0, 0.0, 1.0);
          vec3 col = mix(uHorizonColor, uTopColor, pow(h, 0.65));
          col = mix(col, vec3(0.95, 0.98, 1.0), clamp(uFlash, 0.0, 1.0));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    const skyMesh = new THREE.Mesh(skyGeo, this.skyMat);
    this.group.add(skyMesh);

    // Cratered full moon + luminous atmospheric halo
    this.moonGroup = new THREE.Group();
    const moonGeo = new THREE.SphereGeometry(2.5, 28, 28);
    const moonMat = new THREE.MeshBasicMaterial({
      map: this.textures.moonMap,
      color: 0xf6f8ff,
      fog: false,
    });
    this.moonMesh = new THREE.Mesh(moonGeo, moonMat);
    this.moonGroup.add(this.moonMesh);

    const haloMat = new THREE.SpriteMaterial({
      map: this.textures.softGlowMap,
      color: 0xcfe2ff,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    this.moonHalo = new THREE.Sprite(haloMat);
    this.moonHalo.scale.set(16, 16, 1);
    this.moonGroup.add(this.moonHalo);

    this.moonGroup.position.set(-16, 16.5, -52);
    this.group.add(this.moonGroup);
  }

  private buildStars(): void {
    const count = 650;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const x = (seededRand(i * 3 + 1) - 0.5) * 140;
      const y = 6 + seededRand(i * 3 + 2) * 38;
      const z = -54 - seededRand(i * 3 + 3) * 18;
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.starsMat = new THREE.PointsMaterial({
      color: 0xeef5ff,
      size: 0.32,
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
    // Rich mossy undulating forest floor
    const groundGeo = new THREE.PlaneGeometry(180, 68, 72, 24);
    const pos = groundGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const gx = pos.getX(i);
      const gy = pos.getY(i); // becomes -z after rotateX
      const worldZ = -gy;
      // Keep the archer's playable clearing strip (z in [-3, 3]) flat and clean; gently roll hills behind!
      const distFromPath = Math.max(0, Math.abs(worldZ) - 2.6);
      let hill = 0;
      if (worldZ < -2.6) {
        hill =
          Math.min(3.6, distFromPath * 0.14) +
          Math.sin(gx * 0.14) * 0.65 * Math.min(1, distFromPath / 8) +
          Math.cos(gx * 0.31 + worldZ * 0.2) * 0.25 * Math.min(1, distFromPath / 5);
      } else if (worldZ > 3.0) {
        hill = Math.sin(gx * 0.25) * 0.25;
      }
      pos.setZ(i, hill);
    }
    groundGeo.computeVertexNormals();

    this.groundMat = new THREE.MeshStandardMaterial({
      map: this.textures.groundMap,
      bumpMap: this.textures.groundBump,
      bumpScale: 0.32,
      roughness: 0.92,
      metalness: 0.04,
      color: 0x9cb38a,
    });
    const groundMesh = new THREE.Mesh(groundGeo, this.groundMat);
    groundMesh.rotation.x = -Math.PI / 2;
    groundMesh.position.set(0, 0, -14);
    groundMesh.receiveShadow = true;
    this.group.add(groundMesh);

    // Instanced swaying 3D organic curved grass tufts (5 arching tapered blades per tuft!)
    const bladeCount = highQuality ? 1050 : 520;
    const tuftGeo = this.createGrassTuftGeometry();
    const bladeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.78,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    this.grassInstanced = new THREE.InstancedMesh(tuftGeo, bladeMat, bladeCount);
    this.grassInstanced.receiveShadow = true;

    for (let i = 0; i < bladeCount; i++) {
      const x = (seededRand(i * 7 + 11) - 0.5) * 48;
      // Cluster along foreground lip (z: 1.8..5.0) and midground meadow border (z: -1.6..-7.8)
      const front = i % 3 === 0;
      const z = front
        ? 1.75 + seededRand(i * 7 + 12) * 3.3
        : -1.55 - seededRand(i * 7 + 12) * 6.4;
      const scale = 0.72 + seededRand(i * 7 + 13) * 1.15;
      const rotY = seededRand(i * 7 + 14) * Math.PI * 2;
      const phase = seededRand(i * 7 + 15) * Math.PI * 2;
      this.grassBaseTransforms.push({ x, z, scale, rotY, phase });
    }
    this.group.add(this.grassInstanced);
  }

  private createGrassTuftGeometry(): THREE.BufferGeometry {
    // 5 arching, tapered realistic blades fanning outward with darker root-to-tip shading
    const positions: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    const blades = 5;
    let vOffset = 0;

    for (let b = 0; b < blades; b++) {
      const ang = (b / blades) * Math.PI * 2 + seededRand(b * 13) * 0.5;
      const cosA = Math.cos(ang);
      const sinA = Math.sin(ang);
      const height = 0.55 + seededRand(b * 17) * 0.42;
      const lean = 0.22 + seededRand(b * 23) * 0.24;
      const baseW = 0.055;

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

        // Darker earthy root -> lush moonlit green tip
        const r = 0.09 + t * 0.14;
        const g = 0.19 + t * 0.34;
        const bl = 0.07 + t * 0.1;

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

  private createRealisticTree(seed: number, scale: number, isForeground: boolean, isDead = false): THREE.Group {
    const tree = new THREE.Group();
    const barkMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      bumpMap: this.textures.barkBump,
      bumpScale: isForeground ? 0.5 : 0.35,
      roughness: 0.88,
      color: isForeground ? 0x4b3a2e : isDead ? 0x524840 : 0x6e5a49,
    });

    const trunkH = (isForeground ? 14.5 : 10.2) * scale;
    const baseR = (isForeground ? 0.72 : 0.5) * scale;
    const topR = baseR * 0.38;

    // Slight natural curve via stacked segments
    const trunkGeo = new THREE.CylinderGeometry(topR, baseR, trunkH, 12, 6);
    const tPos = trunkGeo.attributes.position;
    for (let i = 0; i < tPos.count; i++) {
      const y = tPos.getY(i);
      const t = (y + trunkH * 0.5) / trunkH;
      const bend = Math.sin(t * Math.PI + seed) * 0.32 * scale;
      const rootFlare = t < 0.18 ? 1 + (0.18 - t) * 3.2 : 1;
      tPos.setX(i, tPos.getX(i) * rootFlare + bend);
      tPos.setZ(i, tPos.getZ(i) * rootFlare);
    }
    trunkGeo.computeVertexNormals();

    const trunk = new THREE.Mesh(trunkGeo, barkMat);
    trunk.position.y = trunkH * 0.5 - 0.15;
    trunk.castShadow = !isForeground;
    trunk.receiveShadow = true;
    tree.add(trunk);

    // Gnarled spreading limbs & sub-twigs
    const branchCount = isDead ? 6 : 5;
    for (let b = 0; b < branchCount; b++) {
      const bh = trunkH * (0.44 + b * 0.11);
      const side = b % 2 === 0 ? 1 : -1;
      const bLen = (2.8 + seededRand(seed + b * 17) * 2.4) * scale;
      const bGeo = new THREE.CylinderGeometry(topR * 0.18, topR * 0.58, bLen, 7);
      const branch = new THREE.Mesh(bGeo, barkMat);
      branch.position.set(side * bLen * 0.36, bh, (seededRand(seed + b * 23) - 0.5) * 0.6);
      branch.rotation.z = -side * (0.65 + seededRand(seed + b * 31) * 0.42);
      branch.rotation.y = (seededRand(seed + b * 41) - 0.5) * 0.7;
      branch.castShadow = !isForeground;
      tree.add(branch);
    }

    if (!isDead) {
      // Realistic intersecting botanical leaf-bough planes (no smooth low-poly spheres!)
      const foliageColors = isForeground
        ? [0x3b5832, 0x486234, 0x5c5b2e, 0x694529]
        : [0x5d844b, 0x719452, 0x899a54, 0x997648];

      const clusterCount = isForeground ? 14 : 12;
      for (let c = 0; c < clusterCount; c++) {
        const col = foliageColors[Math.floor(seededRand(seed + c * 53) * foliageColors.length)];
        const leafMat = new THREE.MeshStandardMaterial({
          map: this.textures.foliageMap,
          color: col,
          alphaTest: 0.34,
          roughness: 0.82,
          side: THREE.DoubleSide,
        });

        const cx = (seededRand(seed + c * 11) - 0.5) * 5.8 * scale;
        const cy = trunkH * (0.62 + seededRand(seed + c * 13) * 0.42);
        const cz = (seededRand(seed + c * 19) - 0.5) * 2.4 * scale;
        const r = (2.2 + seededRand(seed + c * 29) * 1.9) * scale;

        // Crossed 3D bough planes create dense, organic leafy volume from every angle
        const cardGeo = new THREE.PlaneGeometry(r * 2.3, r * 2.0);
        const card1 = new THREE.Mesh(cardGeo, leafMat);
        card1.position.set(cx, cy, cz);
        card1.rotation.set(
          (seededRand(seed + c * 67) - 0.5) * 0.5,
          (seededRand(seed + c * 71) - 0.5) * 0.7,
          seededRand(seed + c * 61) * Math.PI * 2
        );
        card1.castShadow = !isForeground;
        tree.add(card1);

        const card2 = new THREE.Mesh(cardGeo, leafMat);
        card2.position.set(cx, cy, cz);
        card2.rotation.set(
          0.45 + (seededRand(seed + c * 73) - 0.5) * 0.4,
          Math.PI * 0.45 + (seededRand(seed + c * 79) - 0.5) * 0.5,
          seededRand(seed + c * 83) * Math.PI * 2
        );
        tree.add(card2);
      }
    }

    return tree;
  }

  private buildFarMountains(): void {
    // Distant silhouetted pine ridge & misty hills (slowest parallax 0.16x)
    const ridgeMat = new THREE.MeshStandardMaterial({
      color: 0x162226,
      roughness: 0.98,
    });
    const span = WORLD_WIDTH * 1.1;
    for (let i = 0; i < 16; i++) {
      const bx = (i / 16 - 0.5) * span;
      const w = 12 + seededRand(i * 13 + 7) * 14;
      const h = 8 + seededRand(i * 13 + 9) * 11;
      const geo = new THREE.ConeGeometry(w, h, 5);
      const hill = new THREE.Mesh(geo, ridgeMat);
      hill.position.set(bx, h * 0.36 - 0.8, -36 - seededRand(i * 17) * 6);
      hill.scale.set(1.6, 1, 0.45);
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
    // Dense ancient woodland trees along the midground hills (parallax 0.45x)
    const span = WORLD_WIDTH;
    const count = 26;
    for (let i = 0; i < count; i++) {
      const bx = (i / count - 0.5) * span + (seededRand(i * 31) - 0.5) * 3.0;
      const scale = 0.72 + seededRand(i * 37) * 0.55;
      const isDead = i % 7 === 0;
      const tree = this.createRealisticTree(i * 19 + 5, scale, false, isDead);
      const z = -12 - seededRand(i * 43) * 13;
      const y = Math.max(0, (-z - 8) * 0.11);
      tree.position.set(bx, y, z);
      this.group.add(tree);
      this.parallaxItems.push({
        object: tree,
        baseX: bx,
        parallax: 0.45 + (z + 25) * 0.012,
        wrapSpan: span,
        swayPhase: seededRand(i * 59) * Math.PI * 2,
        swayAmp: 0.008,
      });
    }
  }

  private buildMidgroundLandmarks(): void {
    // Faithful 3D recreations of the iconic C64 Forbidden Forest scrolling landmarks (parallax 0.78x):
    // 1. Shimmering Moonlit Pond
    // 2. Ancient Four-Posted Shrine Structure (red-brown timber pillars + dark beam)
    // 3. Fallen Hollow Giant Oak Log
    // 4. Mossy Boulders, Bushes & Ferns
    const span = WORLD_WIDTH;

    // 1. Woodland Pond (seen clearly in the C64 longplay!)
    const pondGroup = new THREE.Group();
    const pondGeo = new THREE.CircleGeometry(3.8, 28);
    this.pondMat = new THREE.MeshStandardMaterial({
      color: 0x1a4b88,
      emissive: 0x0a1c36,
      emissiveIntensity: 0.35,
      roughness: 0.12,
      metalness: 0.65,
      bumpMap: this.textures.waterBump,
      bumpScale: 0.06,
    });
    const pondWater = new THREE.Mesh(pondGeo, this.pondMat);
    pondWater.rotation.x = -Math.PI / 2;
    pondWater.scale.set(1.55, 0.72, 1);
    pondWater.position.y = 0.06;
    pondGroup.add(pondWater);

    // Mossy stones around pond edge
    const rockMat = new THREE.MeshStandardMaterial({ color: 0x3b403c, roughness: 0.92 });
    for (let r = 0; r < 14; r++) {
      const a = (r / 14) * Math.PI * 2;
      const rock = new THREE.Mesh(new THREE.DodecahedronGeometry(0.45 + seededRand(r * 9) * 0.45, 1), rockMat);
      rock.position.set(Math.cos(a) * 5.7, 0.14, Math.sin(a) * 2.6);
      rock.scale.set(1.3, 0.55, 1.0);
      pondGroup.add(rock);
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

    // 2. Iconic Four-Posted Ancient Timber Structure (red-brown posts + dark roof beam!)
    const shrineGroup = new THREE.Group();
    const postMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      color: 0x7d3221,
      roughness: 0.88,
    });
    const lintelMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      color: 0x201a16,
      roughness: 0.94,
    });
    const postXs = [-2.2, -0.75, 0.75, 2.2];
    for (const px of postXs) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.26, 3.8, 8), postMat);
      post.position.set(px, 1.9, 0);
      post.castShadow = true;
      post.receiveShadow = true;
      shrineGroup.add(post);
    }
    const lintel = new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.65, 0.9), lintelMat);
    lintel.position.set(0, 3.9, 0);
    lintel.castShadow = true;
    shrineGroup.add(lintel);

    const roofCap = new THREE.Mesh(new THREE.BoxGeometry(6.1, 0.25, 1.3), lintelMat);
    roofCap.position.set(0, 4.3, 0);
    shrineGroup.add(roofCap);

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

    // 3. Fallen Hollow Giant Oak Log
    const logGroup = new THREE.Group();
    const logMat = new THREE.MeshStandardMaterial({
      map: this.textures.barkMap,
      bumpMap: this.textures.barkBump,
      bumpScale: 0.25,
      color: 0x3b2c22,
      roughness: 0.94,
    });
    const logMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.92, 6.2, 10, 1, true), logMat);
    logMesh.rotation.z = Math.PI / 2 - 0.08;
    logMesh.position.set(0, 0.65, 0);
    logMesh.castShadow = true;
    logMesh.receiveShadow = true;
    logGroup.add(logMesh);

    const brokenStub = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.34, 2.2, 7), logMat);
    brokenStub.position.set(1.3, 1.45, -0.2);
    brokenStub.rotation.z = -0.6;
    logGroup.add(brokenStub);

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

    // 4. Organic Leafy Midground Bushes & Woodland Ferns (botanical foliage cards!)
    const bushLeafMat = new THREE.MeshStandardMaterial({
      map: this.textures.foliageMap,
      color: 0x567d44,
      alphaTest: 0.35,
      roughness: 0.84,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 24; i++) {
      const bx = (i / 24 - 0.5) * span + (seededRand(i * 67) - 0.5) * 2.5;
      const bush = new THREE.Group();
      const cards = 4 + Math.floor(seededRand(i * 71) * 3);
      for (let p = 0; p < cards; p++) {
        const w = 1.65 + seededRand(i * 73 + p) * 1.35;
        const h = 1.25 + seededRand(i * 75 + p) * 0.85;
        const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), bushLeafMat);
        m.position.set((p - cards * 0.5) * 0.45, h * 0.44, (seededRand(i * 79 + p) - 0.5) * 0.6);
        m.rotation.set(
          -0.12 + (seededRand(i * 81 + p) - 0.5) * 0.3,
          (seededRand(i * 85 + p) - 0.5) * 1.1,
          (seededRand(i * 87 + p) - 0.5) * 0.45
        );
        m.castShadow = true;
        m.receiveShadow = true;
        bush.add(m);
      }
      bush.position.set(bx, 0, -4.2 - seededRand(i * 83) * 3.8);
      this.group.add(bush);
      this.parallaxItems.push({
        object: bush,
        baseX: bx,
        parallax: 0.78,
        wrapSpan: span,
        swayPhase: seededRand(i * 89) * Math.PI * 2,
        swayAmp: 0.015,
      });
    }
  }

  private buildForegroundFraming(): void {
    // Dramatic silhouetted foreground trees scrolling faster than the player (1.38x parallax)
    // Creates the legendary Forbidden Forest deep multi-plane depth!
    const span = WORLD_WIDTH * 0.9;
    const fgCount = 10;
    for (let i = 0; i < fgCount; i++) {
      // Space them well apart so they frame the view without obstructing the archer
      const bx = (i / fgCount - 0.5) * span + 5.5;
      const scale = 1.05 + seededRand(i * 101) * 0.35;
      const fgTree = this.createRealisticTree(i * 113 + 7, scale, true, false);
      fgTree.position.set(bx, -0.35, 5.2 + seededRand(i * 107) * 1.4);
      this.group.add(fgTree);
      this.parallaxItems.push({
        object: fgTree,
        baseX: bx,
        parallax: 1.38,
        wrapSpan: span,
        swayPhase: seededRand(i * 109) * Math.PI * 2,
        swayAmp: 0.006,
      });
    }
  }

  private buildAtmosphereParticles(highQuality: boolean): void {
    // 1. Drifting eerie forest mist sheets
    const mistCount = highQuality ? 10 : 6;
    for (let i = 0; i < mistCount; i++) {
      const mat = new THREE.SpriteMaterial({
        map: this.textures.mistMap,
        color: 0xaec4db,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      const baseX = (i / mistCount - 0.5) * 44;
      sprite.position.set(baseX, 1.4 + seededRand(i * 131) * 2.2, -3 - seededRand(i * 137) * 10);
      sprite.scale.set(16 + seededRand(i * 139) * 8, 5.5 + seededRand(i * 149) * 2.5, 1);
      this.group.add(sprite);
      this.mistSprites.push({
        sprite,
        baseX,
        speed: 0.22 + seededRand(i * 151) * 0.25,
      });
    }

    // 2. Floating golden-green woodland fireflies / spores
    const ffCount = highQuality ? 90 : 45;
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
      color: 0xd9ff8a,
      size: 0.34,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.firefliesPoints = new THREE.Points(ffGeo, ffMat);
    this.group.add(this.firefliesPoints);
  }

  public addBloodSplatter(worldOffsetX: number): void {
    const geo = new THREE.CircleGeometry(0.45 + Math.random() * 0.45, 12);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x7c0808,
      roughness: 0.25,
      metalness: 0.1,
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

    // Clear previous bolt meshes
    while (this.lightningBoltGroup.children.length > 0) {
      const child = this.lightningBoltGroup.children[0] as THREE.Line;
      this.lightningBoltGroup.remove(child);
      child.geometry.dispose();
      (child.material as THREE.Material).dispose();
    }

    // Build jagged branching 3D lightning bolt across the storm sky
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

    const boltGeo = new THREE.BufferGeometry().setFromPoints(points);
    const boltMat = new THREE.LineBasicMaterial({ color: 0xffffff });
    const mainBolt = new THREE.Line(boltGeo, boltMat);
    this.lightningBoltGroup.add(mainBolt);

    // Side fork
    const forkStart = points[4];
    const forkPts = [
      forkStart.clone(),
      forkStart.clone().add(new THREE.Vector3(2.4, -3.2, 0)),
      forkStart.clone().add(new THREE.Vector3(3.8, -6.5, 0)),
    ];
    const forkLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(forkPts),
      new THREE.LineBasicMaterial({ color: 0xcce8ff })
    );
    this.lightningBoltGroup.add(forkLine);
  }

  public getLightningFlash(): number {
    return this.lightningFlashIntensity;
  }

  public spawnFirework(): void {
    const count = 48;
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
      const speed = 3.5 + Math.random() * 6.0;
      velocities[i * 3] = Math.sin(phi) * Math.cos(theta) * speed;
      velocities[i * 3 + 1] = Math.cos(phi) * speed;
      velocities[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * speed * 0.4;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const colors = [0xffe95c, 0xfff59d, 0xffb74d, 0xffffff, 0x80f2ff];
    const mat = new THREE.PointsMaterial({
      color: colors[Math.floor(Math.random() * colors.length)],
      size: 0.55,
      map: this.textures.softGlowMap,
      transparent: true,
      opacity: 1,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    const points = new THREE.Points(geo, mat);
    this.group.add(points);
    this.fireworkBursts.push({ points, velocities, age: 0, maxAge: 1.5 });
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

    // 2. Scroll ground texture seamlessly with worldX (1.0x)
    this.textures.groundMap.offset.x = (worldX / 180) * 24;
    this.textures.groundBump.offset.x = (worldX / 180) * 24;

    // 3. Animate pond ripples
    this.textures.waterBump.offset.x = elapsed * 0.03;
    this.textures.waterBump.offset.y = Math.sin(elapsed * 0.4) * 0.04;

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

    // 5. Drifting woodland mist & fireflies
    for (const m of this.mistSprites) {
      const mx = wrapCoord(m.baseX - worldX * 0.65 + elapsed * m.speed, 44);
      m.sprite.position.x = mx;
      (m.sprite.material as THREE.SpriteMaterial).opacity = stage.isStorm
        ? 0.05 + this.lightningFlashIntensity * 0.35
        : this.isVictorySky
        ? 0.06
        : 0.22;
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
    (this.firefliesPoints.material as THREE.PointsMaterial).opacity = stage.isStorm ? 0.06 : 0.68;

    // 6. Smooth day -> dusk -> deep night -> storm -> bright cyan victory sky transitions!
    const lerpRate = Math.min(1, dt * 1.8);
    const targetSkyTop = new THREE.Color(this.isVictorySky ? 0x0ea5e9 : stage.skyTopHex);
    const targetSkyHorizon = new THREE.Color(this.isVictorySky ? 0x67e8f9 : stage.skyHorizonHex);
    const targetFog = new THREE.Color(this.isVictorySky ? 0x38bdf8 : stage.fogHex);
    const targetMoonColor = new THREE.Color(this.isVictorySky ? 0xfff8dc : stage.moonLightColor);
    const targetGroundTint = new THREE.Color(this.isVictorySky ? 0x4f7a38 : stage.groundTint);

    this.curSkyTop.lerp(targetSkyTop, lerpRate);
    this.curSkyHorizon.lerp(targetSkyHorizon, lerpRate);
    this.curFogColor.lerp(targetFog, lerpRate);
    this.curMoonColor.lerp(targetMoonColor, lerpRate);
    this.curGroundTint.lerp(targetGroundTint, lerpRate);
    this.curFogDensity += ((this.isVictorySky ? 0.008 : stage.fogDensity) - this.curFogDensity) * lerpRate;
    this.curAmbient += ((this.isVictorySky ? 1.35 : stage.ambientIntensity) - this.curAmbient) * lerpRate;
    this.curMoonIntensity += ((this.isVictorySky ? 1.85 : stage.moonLightIntensity) - this.curMoonIntensity) * lerpRate;

    // Lightning flash decay
    if (this.lightningFlashIntensity > 0) {
      this.lightningFlashIntensity = Math.max(0, this.lightningFlashIntensity - dt * 2.8);
      if (this.lightningFlashIntensity < 0.25 && this.lightningBoltGroup.children.length > 0) {
        while (this.lightningBoltGroup.children.length > 0) {
          const child = this.lightningBoltGroup.children[0] as THREE.Line;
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

    this.ambientLight.intensity = this.curAmbient + flash * 2.4;
    this.moonLight.intensity = this.curMoonIntensity + flash * 1.4;
    this.moonLight.color.copy(this.curMoonColor);
    this.flashLight.intensity = flash * 4.2;

    // Ground & pond color response
    this.groundMat.color.copy(this.curGroundTint).multiplyScalar(1.9).lerp(new THREE.Color(0xffffff), flash * 0.4);
    this.pondMat.emissiveIntensity = this.isVictorySky ? 0.6 : 0.35 + flash * 0.9;

    // Moon elevation & visibility
    const targetMoonY = 3.5 + stage.moonElevation * 16.5;
    this.moonGroup.position.y += (targetMoonY - this.moonGroup.position.y) * lerpRate;
    this.moonGroup.position.x = -15 - wrapCoord(worldX * 0.04, 60) * 0.15;
    this.moonGroup.visible = stage.moonVisible && !this.isVictorySky;

    // Stars visibility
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
