import * as THREE from 'three';
import { ProceduralTextureSet } from './textures';

export type MonsterKind =
  | 'spider'
  | 'wasp'
  | 'frog'
  | 'wyrm'
  | 'skeleton'
  | 'phantom'
  | 'snake'
  | 'demogorgon';

export interface MonsterEntity {
  id: number;
  kind: MonsterKind;
  mesh: THREE.Group;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  dir: -1 | 1;
  hp: number;
  maxHp: number;
  age: number;
  animPhase: number;
  attackCooldown: number;
  cycleCount: number;
  hitFlashTimer: number;
  radius: number;
  limbs: THREE.Object3D[];
  wings: THREE.Object3D[];
  headNode?: THREE.Object3D;
  bodyMaterials: THREE.MeshStandardMaterial[];
  eyeMaterials: THREE.MeshBasicMaterial[];
  baseY: number;
  stateTimer: number;
  isDying: boolean;
  deathAge: number;
}

export interface ArrowProjectile {
  mesh: THREE.Group;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  age: number;
  stuck: boolean;
}

export interface EnemyProjectile {
  mesh: THREE.Group;
  kind: 'fire' | 'venom' | 'bolt';
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  age: number;
  radius: number;
}

export interface BurstParticle {
  points: THREE.Points;
  velocities: Float32Array;
  age: number;
  maxAge: number;
  gravity: number;
}

let nextMonsterId = 1;

/**
 * Generates an organic tapering 3D spline tube with custom radius profile function.
 */
function createTaperedSplineTube(
  points: THREE.Vector3[],
  tubularSegs: number,
  radialSegs: number,
  radiusFn: (t: number) => number,
  uvRepeatY = 3
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    const center = curve.getPointAt(t);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    const r = Math.max(0.005, radiusFn(t));

    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const theta = u * Math.PI * 2;
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      positions.push(
        center.x + r * (c * N.x + s * B.x),
        center.y + r * (c * N.y + s * B.y),
        center.z + r * (c * N.z + s * B.z)
      );
      uvs.push(u * 2, t * uvRepeatY);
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

function createLatheMesh(
  profile: [number, number][],
  segs: number,
  mat: THREE.Material,
  ridgeFreq = 0,
  ridgeAmp = 0
): THREE.Mesh {
  const pts = profile.map(([r, y]) => new THREE.Vector2(r, y));
  const geo = new THREE.LatheGeometry(pts, segs);
  if (ridgeFreq > 0 && ridgeAmp > 0) {
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const ang = Math.atan2(z, x);
      const mod = 1 + Math.sin(ang * ridgeFreq + y * 6) * ridgeAmp;
      pos.setX(i, x * mod);
      pos.setZ(i, z * mod);
    }
    geo.computeVertexNormals();
  }
  const m = new THREE.Mesh(geo, mat);
  m.castShadow = true;
  return m;
}

export class MonsterFactory {
  private readonly textures: ProceduralTextureSet;

  constructor(textures: ProceduralTextureSet) {
    this.textures = textures;
  }

  public createMonster(
    kind: MonsterKind,
    spawnSide: -1 | 1,
    speedMult: number,
    demogorgonHp = 3
  ): MonsterEntity {
    const id = nextMonsterId++;
    const mesh = new THREE.Group();
    const limbs: THREE.Object3D[] = [];
    const wings: THREE.Object3D[] = [];
    const bodyMaterials: THREE.MeshStandardMaterial[] = [];
    const eyeMaterials: THREE.MeshBasicMaterial[] = [];
    let headNode: THREE.Object3D | undefined;
    let x = spawnSide * (14.5 + Math.random() * 3.5);
    let y = 0;
    let vx = -spawnSide * 4.2 * speedMult;
    let vy = 0;
    let radius = 0.95;
    let hp = 1;
    let baseY = 0;

    if (kind === 'spider') {
      // ===== AAA GIANT FOREST ARACHNID =====
      const chitinMat = new THREE.MeshStandardMaterial({
        color: 0x1a171c,
        normalMap: this.textures.leatherNormal,
        normalScale: new THREE.Vector2(1.4, 1.4),
        roughness: 0.28,
        metalness: 0.35,
      });
      const hairyAbdMat = new THREE.MeshStandardMaterial({
        color: 0x261a18,
        normalMap: this.textures.barkNormal,
        normalScale: new THREE.Vector2(1.6, 1.6),
        roughness: 0.72,
        metalness: 0.12,
      });
      const redMarkMat = new THREE.MeshStandardMaterial({
        color: 0xc81414,
        emissive: 0x7a0808,
        emissiveIntensity: 0.75,
        roughness: 0.3,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff2828 });
      bodyMaterials.push(chitinMat, hairyAbdMat);
      eyeMaterials.push(eyeMat);

      // Sculpted bulbous hairy spider abdomen + spinnerets
      const abd = createLatheMesh(
        [
          [0.02, -0.78],
          [0.34, -0.62],
          [0.62, -0.25],
          [0.64, 0.2],
          [0.38, 0.56],
          [0.14, 0.72],
        ],
        16,
        hairyAbdMat,
        6,
        0.04
      );
      abd.rotation.z = Math.PI / 2 - 0.18;
      abd.position.set(-0.62, 0.72, 0);
      mesh.add(abd);

      // Crimson dorsal hourglass warning emblem
      const mark = new THREE.Mesh(new THREE.OctahedronGeometry(0.18, 0), redMarkMat);
      mark.scale.set(1.5, 0.4, 0.9);
      mark.position.set(-0.65, 1.32, 0);
      mesh.add(mark);

      // Armored sculpted cephalothorax
      const thorax = createLatheMesh(
        [
          [0.14, -0.35],
          [0.38, -0.15],
          [0.44, 0.12],
          [0.32, 0.38],
          [0.12, 0.48],
        ],
        14,
        chitinMat
      );
      thorax.rotation.z = -Math.PI / 2;
      thorax.scale.set(0.85, 1, 1.05);
      thorax.position.set(0.32, 0.56, 0);
      mesh.add(thorax);

      // 8 glistening ruby eyes in arachnid cluster + curved venomous fangs + pedipalps
      const eyeLayout = [
        [0.74, 0.66, -0.07, 0.055],
        [0.74, 0.66, 0.07, 0.055],
        [0.7, 0.74, -0.15, 0.042],
        [0.7, 0.74, 0.15, 0.042],
        [0.64, 0.78, -0.23, 0.032],
        [0.64, 0.78, 0.23, 0.032],
        [0.72, 0.57, -0.13, 0.034],
        [0.72, 0.57, 0.13, 0.034],
      ];
      for (const [ex, ey, ez, er] of eyeLayout) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(er, 8, 8), eyeMat);
        eye.position.set(ex, ey, ez);
        mesh.add(eye);
      }
      for (const s of [-1, 1]) {
        const fangGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.7, 0.52, s * 0.12),
            new THREE.Vector3(0.88, 0.42, s * 0.15),
            new THREE.Vector3(0.78, 0.2, s * 0.07),
          ],
          8,
          6,
          (t) => 0.065 * (1 - t * 0.85)
        );
        mesh.add(new THREE.Mesh(fangGeo, chitinMat));

        const palpGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.62, 0.5, s * 0.22),
            new THREE.Vector3(0.95, 0.65, s * 0.36),
            new THREE.Vector3(1.12, 0.35, s * 0.32),
          ],
          8,
          6,
          (t) => 0.048 * (1 - t * 0.55)
        );
        mesh.add(new THREE.Mesh(palpGeo, hairyAbdMat));
      }

      // 8 sculpted multi-jointed curved arachnid legs!
      for (const side of [-1, 1]) {
        for (let i = 0; i < 4; i++) {
          const legPivot = new THREE.Group();
          legPivot.position.set(0.32 - i * 0.2, 0.54, side * 0.3);
          const spreadX = (1.5 - i) * 0.42;
          const legGeo = createTaperedSplineTube(
            [
              new THREE.Vector3(0, 0, 0),
              new THREE.Vector3(spreadX * 0.45, 0.62, side * 0.42), // high arched patella knee!
              new THREE.Vector3(spreadX * 0.85, 0.18, side * 0.88), // tibia
              new THREE.Vector3(spreadX * 1.05, -0.54, side * 1.08), // tarsus claw touching ground!
            ],
            12,
            7,
            (t) => 0.068 * (1 - t * 0.68)
          );
          const legMesh = new THREE.Mesh(legGeo, chitinMat);
          legMesh.castShadow = true;
          legPivot.add(legMesh);
          mesh.add(legPivot);
          limbs.push(legPivot);
        }
      }

      y = 0;
      vx = -spawnSide * (4.6 + Math.random() * 1.4) * speedMult;
      radius = 0.96;
    } else if (kind === 'wasp') {
      // ===== AAA KILLER GIANT HORNET =====
      const goldChitin = new THREE.MeshStandardMaterial({
        color: 0xf7c518,
        emissive: 0x3b2800,
        normalMap: this.textures.leatherNormal,
        roughness: 0.24,
        metalness: 0.32,
      });
      const ebonyChitin = new THREE.MeshStandardMaterial({
        color: 0x15151a,
        normalMap: this.textures.leatherNormal,
        roughness: 0.22,
        metalness: 0.48,
      });
      const wingMat = new THREE.MeshStandardMaterial({
        map: this.textures.wingMap,
        color: 0xe6f4ff,
        roughness: 0.12,
        metalness: 0.25,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff7714 });
      bodyMaterials.push(goldChitin, ebonyChitin);
      eyeMaterials.push(eyeMat);

      // Tapered armored banded hornet gaster (abdomen)
      const gasterCurve = [
        [-0.3, 0.05, 0.24],
        [-0.56, 0.02, 0.36],
        [-0.86, -0.05, 0.34],
        [-1.14, -0.14, 0.25],
        [-1.38, -0.22, 0.14],
      ];
      gasterCurve.forEach(([gx, gy, gr], idx) => {
        const seg = createLatheMesh(
          [
            [gr * 0.72, -0.16],
            [gr, 0],
            [gr * 0.76, 0.16],
          ],
          14,
          idx % 2 === 0 ? goldChitin : ebonyChitin
        );
        seg.rotation.z = Math.PI / 2 + 0.18;
        seg.position.set(gx, gy, 0);
        mesh.add(seg);
      });

      // Curved metallic venomous stinger
      const stingerGeo = createTaperedSplineTube(
        [
          new THREE.Vector3(-1.42, -0.23, 0),
          new THREE.Vector3(-1.68, -0.34, 0),
          new THREE.Vector3(-1.92, -0.48, 0),
        ],
        8,
        6,
        (t) => 0.06 * (1 - t * 0.9)
      );
      mesh.add(new THREE.Mesh(stingerGeo, ebonyChitin));

      // Armored sculpted thorax + narrow petiole waist
      const thorax = createLatheMesh(
        [
          [0.12, -0.36],
          [0.34, -0.12],
          [0.38, 0.14],
          [0.24, 0.38],
        ],
        14,
        ebonyChitin
      );
      thorax.rotation.z = -Math.PI / 2;
      thorax.position.set(0.18, 0.1, 0);
      mesh.add(thorax);

      // Angular hornet head + compound eyes + antennae + mandibles
      const head = createLatheMesh(
        [
          [0.08, -0.26],
          [0.24, -0.06],
          [0.28, 0.16],
          [0.12, 0.28],
        ],
        12,
        goldChitin
      );
      head.position.set(0.62, 0.04, 0);
      head.rotation.z = -0.3;
      mesh.add(head);

      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.13, 10, 10), eyeMat);
        eye.scale.set(0.85, 1.35, 0.72);
        eye.position.set(0.68, 0.1, s * 0.18);
        mesh.add(eye);

        const ant = createTaperedSplineTube(
          [
            new THREE.Vector3(0.76, 0.22, s * 0.08),
            new THREE.Vector3(0.98, 0.36, s * 0.18),
            new THREE.Vector3(1.18, 0.28, s * 0.24),
          ],
          6,
          5,
          (t) => 0.022 * (1 - t * 0.5)
        );
        mesh.add(new THREE.Mesh(ant, ebonyChitin));

        // 4 veined translucent wings (forewing + hindwing per side!)
        const wingPivot = new THREE.Group();
        wingPivot.position.set(0.18, 0.36, s * 0.16);
        const foreWing = new THREE.Mesh(new THREE.PlaneGeometry(1.45, 0.62), wingMat);
        foreWing.position.set(-0.22, 0, s * 0.62);
        foreWing.rotation.x = Math.PI / 2;
        foreWing.rotation.z = s * -0.22;
        wingPivot.add(foreWing);

        const hindWing = new THREE.Mesh(new THREE.PlaneGeometry(0.95, 0.42), wingMat);
        hindWing.position.set(-0.48, -0.02, s * 0.42);
        hindWing.rotation.x = Math.PI / 2;
        hindWing.rotation.z = s * -0.42;
        wingPivot.add(hindWing);

        mesh.add(wingPivot);
        wings.push(wingPivot);

        // Dangling barbed hornet legs
        const leg = createTaperedSplineTube(
          [
            new THREE.Vector3(0.12, -0.1, s * 0.18),
            new THREE.Vector3(-0.08, -0.45, s * 0.28),
            new THREE.Vector3(-0.34, -0.78, s * 0.22),
          ],
          7,
          5,
          (t) => 0.032 * (1 - t * 0.5)
        );
        mesh.add(new THREE.Mesh(leg, ebonyChitin));
      }

      y = 4.4 + Math.random() * 3.4;
      baseY = y;
      vx = -spawnSide * (5.2 + Math.random() * 1.6) * speedMult;
      radius = 0.88;
    } else if (kind === 'frog') {
      // ===== AAA GIANT SWAMP AMPHIBIAN =====
      const skinMat = new THREE.MeshStandardMaterial({
        color: 0x564628,
        map: this.textures.scaleMap,
        normalMap: this.textures.scaleNormal,
        normalScale: new THREE.Vector2(1.4, 1.4),
        roughness: 0.2, // slimy glossy wet amphibian skin!
        metalness: 0.14,
      });
      const throatMat = new THREE.MeshStandardMaterial({
        color: 0x9b8c52,
        roughness: 0.34,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffee28 });
      const slitMat = new THREE.MeshBasicMaterial({ color: 0x0a0a0c });
      bodyMaterials.push(skinMat, throatMat);
      eyeMaterials.push(eyeMat);

      // Sculpted organic crouching amphibian body
      const body = createLatheMesh(
        [
          [0.06, -0.78],
          [0.48, -0.52],
          [0.68, -0.1],
          [0.64, 0.35],
          [0.44, 0.68],
          [0.14, 0.86],
        ],
        16,
        skinMat,
        7,
        0.055
      );
      body.rotation.z = -Math.PI / 2 + 0.28;
      body.scale.set(0.84, 1.0, 1.15);
      body.position.set(0, 0.55, 0);
      mesh.add(body);

      // Inflated vocal throat sac
      const throat = new THREE.Mesh(new THREE.SphereGeometry(0.42, 12, 10), throatMat);
      throat.scale.set(1.1, 0.78, 0.95);
      throat.position.set(0.48, 0.42, 0);
      mesh.add(throat);

      for (const s of [-1, 1]) {
        // Bulging yellow amphibian eyes with horizontal slit pupils
        const lid = new THREE.Mesh(new THREE.SphereGeometry(0.19, 10, 10), skinMat);
        lid.position.set(0.45, 0.98, s * 0.32);
        mesh.add(lid);
        const orb = new THREE.Mesh(new THREE.SphereGeometry(0.14, 10, 10), eyeMat);
        orb.position.set(0.54, 1.0, s * 0.34);
        mesh.add(orb);
        const slit = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.04, 0.16), slitMat);
        slit.position.set(0.66, 1.0, s * 0.34);
        mesh.add(slit);

        // Forelimbs bracing ground
        const arm = createTaperedSplineTube(
          [
            new THREE.Vector3(0.42, 0.46, s * 0.42),
            new THREE.Vector3(0.62, 0.24, s * 0.52),
            new THREE.Vector3(0.75, 0.05, s * 0.44),
          ],
          8,
          6,
          (t) => 0.12 * (1 - t * 0.4)
        );
        mesh.add(new THREE.Mesh(arm, skinMat));

        // Muscular 3-segment folded leaping hind legs!
        const legPivot = new THREE.Group();
        legPivot.position.set(-0.35, 0.42, s * 0.46);
        const hindGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0, 0, 0),
            new THREE.Vector3(-0.42, 0.26, s * 0.26), // muscular thigh
            new THREE.Vector3(-0.18, -0.32, s * 0.22), // folded calf
            new THREE.Vector3(-0.52, -0.38, s * 0.18), // webbed foot
          ],
          12,
          8,
          (t) => (t < 0.45 ? 0.22 : 0.14 * (1 - (t - 0.45) * 0.5))
        );
        legPivot.add(new THREE.Mesh(hindGeo, skinMat));
        mesh.add(legPivot);
        limbs.push(legPivot);
      }

      const dropFromTop = Math.random() < 0.55;
      if (dropFromTop) {
        x = spawnSide * (5.5 + Math.random() * 6.5);
        y = 10.5;
        vy = -2.2;
        vx = -spawnSide * (2.6 + Math.random() * 1.4) * speedMult;
      } else {
        x = spawnSide * 14.5;
        y = 0;
        vy = 8.8;
        vx = -spawnSide * (4.4 + Math.random() * 1.2) * speedMult;
      }
      radius = 0.94;
    } else if (kind === 'wyrm') {
      // ===== AAA WINGED FIRE-BREATHING WYRM DRAGON =====
      const dragonMat = new THREE.MeshStandardMaterial({
        map: this.textures.scaleMap,
        normalMap: this.textures.scaleNormal,
        normalScale: new THREE.Vector2(1.8, 1.8),
        color: 0xb82e18,
        roughness: 0.42,
        metalness: 0.24,
      });
      const hornMat = new THREE.MeshStandardMaterial({
        color: 0xe6d29a,
        roughness: 0.42,
      });
      const wingMembraneMat = new THREE.MeshStandardMaterial({
        map: this.textures.wingMap,
        color: 0x8c1e12,
        roughness: 0.58,
        transparent: true,
        opacity: 0.92,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffea00 });
      bodyMaterials.push(dragonMat, wingMembraneMat);
      eyeMaterials.push(eyeMat);

      // Continuous sculpted serpentine dragon body + muscular tail!
      const spineGeo = createTaperedSplineTube(
        [
          new THREE.Vector3(-4.2, -0.35, 0),
          new THREE.Vector3(-2.6, 0.15, 0),
          new THREE.Vector3(-1.1, -0.1, 0),
          new THREE.Vector3(0.25, 0.08, 0),
          new THREE.Vector3(1.45, 0.42, 0),
        ],
        24,
        12,
        (t) => {
          if (t < 0.4) return 0.08 + t * 0.95;
          if (t < 0.78) return 0.46 + Math.sin(((t - 0.4) / 0.38) * Math.PI) * 0.22;
          return 0.45 - (t - 0.78) * 0.65;
        },
        6
      );
      const spineMesh = new THREE.Mesh(spineGeo, dragonMat);
      spineMesh.castShadow = true;
      mesh.add(spineMesh);

      // Dorsal spine ridge spikes along back & tail
      for (let sp = 0; sp < 10; sp++) {
        const spike = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.42 - sp * 0.02, 5), hornMat);
        spike.position.set(1.1 - sp * 0.48, 0.55 - sp * 0.04, 0);
        spike.rotation.z = 0.45;
        mesh.add(spike);
      }

      // Articulated Draconic Skull & Snapping Jaw (LETHAL HEADSHOT TARGET!)
      const headGroup = new THREE.Group();
      headGroup.position.set(1.65, 0.48, 0);

      const upperSkull = createLatheMesh(
        [
          [0.06, 0.95],
          [0.24, 0.58],
          [0.36, 0.18],
          [0.42, -0.18],
          [0.25, -0.4],
        ],
        10,
        dragonMat
      );
      upperSkull.rotation.z = -Math.PI / 2;
      upperSkull.scale.set(0.75, 1.0, 0.85);
      upperSkull.position.set(0.32, 0.14, 0);
      headGroup.add(upperSkull);

      // Snapping lower jaw + glowing magma throat
      const lowerJaw = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.95, 6), dragonMat);
      lowerJaw.rotation.z = -Math.PI / 2 - 0.24;
      lowerJaw.position.set(0.45, -0.16, 0);
      headGroup.add(lowerJaw);

      const fireThroat = new THREE.Mesh(
        new THREE.SphereGeometry(0.18, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0xff7b00 })
      );
      fireThroat.position.set(0.45, 0.0, 0);
      headGroup.add(fireThroat);

      for (const s of [-1, 1]) {
        const hornGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.05, 0.34, s * 0.2),
            new THREE.Vector3(-0.32, 0.62, s * 0.35),
            new THREE.Vector3(-0.72, 0.78, s * 0.26),
          ],
          8,
          6,
          (t) => 0.085 * (1 - t * 0.85)
        );
        headGroup.add(new THREE.Mesh(hornGeo, hornMat));

        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.095, 8, 8), eyeMat);
        eye.position.set(0.55, 0.24, s * 0.26);
        headGroup.add(eye);
      }

      mesh.add(headGroup);
      headNode = headGroup;

      // Articulated Skeletal-Fingered Leathery Bat-Dragon Wings!
      for (const s of [-1, 1]) {
        const wingPivot = new THREE.Group();
        wingPivot.position.set(0.25, 0.42, s * 0.38);

        // Leading curved wing bone arm
        const wingArmGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0, 0, 0),
            new THREE.Vector3(0.65, 1.35, s * 0.42),
            new THREE.Vector3(0.2, 2.6, s * 0.78),
          ],
          10,
          6,
          (t) => 0.1 * (1 - t * 0.65)
        );
        wingPivot.add(new THREE.Mesh(wingArmGeo, dragonMat));

        const wingPlane = new THREE.Mesh(new THREE.PlaneGeometry(2.85, 2.75), wingMembraneMat);
        wingPlane.position.set(-0.65, 1.35, s * 0.35);
        wingPlane.rotation.y = s * -0.25;
        wingPlane.rotation.z = Math.PI * 0.46;
        wingPivot.add(wingPlane);

        mesh.add(wingPivot);
        wings.push(wingPivot);
      }

      y = 5.6 + Math.random() * 2.2;
      baseY = y;
      vx = -spawnSide * (3.6 + Math.random() * 0.8) * speedMult;
      radius = 1.48;
      hp = 1;
    } else if (kind === 'skeleton') {
      // ===== AAA ANATOMICAL UNDEAD SKELETON WARRIOR =====
      const boneMat = new THREE.MeshStandardMaterial({
        color: 0xe6decb,
        normalMap: this.textures.barkNormal,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.58,
      });
      const ragMat = new THREE.MeshStandardMaterial({
        color: 0x261f24,
        map: this.textures.clothMap,
        roughness: 0.92,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0x4ade80 });
      const woodMat = new THREE.MeshStandardMaterial({
        color: 0x523b2a,
        map: this.textures.barkMap,
        roughness: 0.84,
      });
      const ironMat = new THREE.MeshStandardMaterial({
        color: 0x9ca3af,
        roughness: 0.35,
        metalness: 0.88,
      });
      bodyMaterials.push(boneMat);
      eyeMaterials.push(eyeMat);

      // Curved vertebral spine + pelvis + 5 anatomical rib pairs
      const spineGeo = createTaperedSplineTube(
        [
          new THREE.Vector3(0, 0.98, 0),
          new THREE.Vector3(-0.04, 1.4, 0),
          new THREE.Vector3(0.03, 1.88, 0),
        ],
        8,
        6,
        () => 0.052
      );
      mesh.add(new THREE.Mesh(spineGeo, boneMat));

      const pelvis = createLatheMesh(
        [
          [0.14, -0.1],
          [0.24, 0.06],
          [0.18, 0.14],
        ],
        10,
        boneMat
      );
      pelvis.scale.set(0.72, 1, 1.15);
      pelvis.position.set(0, 0.98, 0);
      mesh.add(pelvis);

      // Tattered ancient loincloth
      const rag = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.28, 0.52, 8, 1, true), ragMat);
      rag.position.set(0, 0.72, 0);
      mesh.add(rag);

      for (let r = 0; r < 5; r++) {
        const rib = new THREE.Mesh(new THREE.TorusGeometry(0.24 - r * 0.018, 0.026, 6, 12, Math.PI * 1.65), boneMat);
        rib.rotation.x = Math.PI / 2;
        rib.rotation.z = -Math.PI * 0.32;
        rib.position.set(0.04, 1.76 - r * 0.12, 0);
        mesh.add(rib);
      }

      // Anatomically contoured skull with jaw & glowing emerald sockets
      const cranium = createLatheMesh(
        [
          [0.04, -0.22],
          [0.12, -0.14], // jaw
          [0.19, -0.02], // cheekbones
          [0.22, 0.12], // cranium
          [0.04, 0.24],
        ],
        12,
        boneMat
      );
      cranium.position.set(0.05, 2.1, 0);
      mesh.add(cranium);

      const socketMat = new THREE.MeshBasicMaterial({ color: 0x090c0a });
      for (const s of [-1, 1]) {
        const sock = new THREE.Mesh(new THREE.SphereGeometry(0.055, 8, 8), socketMat);
        sock.position.set(0.21, 2.12, s * 0.075);
        const glow = new THREE.Mesh(new THREE.SphereGeometry(0.032, 6, 6), eyeMat);
        glow.position.set(0.24, 2.12, s * 0.075);
        mesh.add(sock, glow);

        // Sculpted femur + tibia leg bones
        const legPivot = new THREE.Group();
        legPivot.position.set(0, 0.96, s * 0.16);
        const legBone = createLatheMesh(
          [
            [0.062, -0.94],
            [0.035, -0.72],
            [0.065, -0.46], // knee condyle
            [0.038, -0.22],
            [0.065, 0],
          ],
          8,
          boneMat
        );
        legPivot.add(legBone);
        mesh.add(legPivot);
        limbs.push(legPivot);
      }

      // Spear-wielding skeletal arm + rusted halberd spear
      const armPivot = new THREE.Group();
      armPivot.position.set(0.08, 1.74, 0.26);
      const armBone = createTaperedSplineTube(
        [
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(0.28, -0.24, 0.06),
          new THREE.Vector3(0.55, -0.06, 0.02),
        ],
        8,
        6,
        () => 0.038
      );
      armPivot.add(new THREE.Mesh(armBone, boneMat));

      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.03, 2.05, 7), woodMat);
      shaft.rotation.z = Math.PI / 2;
      shaft.position.set(0.7, -0.06, 0.02);
      armPivot.add(shaft);
      const spearBlade = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.44, 4), ironMat);
      spearBlade.rotation.z = -Math.PI / 2;
      spearBlade.scale.set(1, 1, 0.35);
      spearBlade.position.set(1.82, -0.06, 0.02);
      armPivot.add(spearBlade);

      mesh.add(armPivot);
      limbs.push(armPivot);

      y = 0;
      vx = -spawnSide * (3.1 + Math.random() * 0.9) * speedMult;
      radius = 0.88;
    } else if (kind === 'phantom') {
      // ===== AAA SPECTRAL FOREST PHANTOM (PINK-VIOLET APPARITION) =====
      const ghostMat = new THREE.MeshStandardMaterial({
        color: 0xf084c4,
        emissive: 0xa2287e,
        emissiveIntensity: 0.82,
        map: this.textures.clothMap,
        roughness: 0.32,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
      });
      const voidMat = new THREE.MeshBasicMaterial({ color: 0x120614 });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      bodyMaterials.push(ghostMat);
      eyeMaterials.push(eyeMat);

      // Billowing multi-folded tattered spectral shroud
      const shroud = createLatheMesh(
        [
          [1.05, 0.0],
          [0.86, 0.75],
          [0.64, 1.55],
          [0.52, 2.25],
          [0.24, 2.65],
        ],
        20,
        ghostMat,
        7,
        0.14
      );
      mesh.add(shroud);

      // Overhanging spectral cowl + hollow void face + glowing white eyes
      const cowl = createLatheMesh(
        [
          [0.44, 2.38],
          [0.52, 2.68],
          [0.42, 3.04],
          [0.08, 3.24],
        ],
        14,
        ghostMat,
        5,
        0.07
      );
      cowl.scale.set(1.15, 1, 0.95);
      mesh.add(cowl);

      const faceVoid = new THREE.Mesh(new THREE.SphereGeometry(0.28, 10, 10), voidMat);
      faceVoid.position.set(0.18, 2.74, 0);
      mesh.add(faceVoid);

      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.068, 8, 8), eyeMat);
        eye.position.set(0.42, 2.78, s * 0.12);
        mesh.add(eye);

        // Reaching spectral clawed sleeves
        const sleeveGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.05, 2.22, s * 0.36),
            new THREE.Vector3(0.55, 2.02, s * 0.44),
            new THREE.Vector3(1.05, 1.85, s * 0.36),
          ],
          10,
          7,
          (t) => 0.22 * (1 - t * 0.65)
        );
        const arm = new THREE.Mesh(sleeveGeo, ghostMat);
        mesh.add(arm);
        limbs.push(arm);
      }

      y = 2.0 + Math.random() * 2.4;
      baseY = y;
      vx = -spawnSide * (2.8 + Math.random() * 1.1) * speedMult;
      radius = 1.12;
    } else if (kind === 'snake') {
      // ===== AAA GIANT SAPPHIRE & GOLD HOODED COBRA =====
      const blueScaleMat = new THREE.MeshStandardMaterial({
        map: this.textures.scaleMap,
        normalMap: this.textures.scaleNormal,
        normalScale: new THREE.Vector2(1.8, 1.8),
        color: 0x2268d6,
        roughness: 0.28,
        metalness: 0.24,
      });
      const goldBandMat = new THREE.MeshStandardMaterial({
        map: this.textures.scaleMap,
        normalMap: this.textures.scaleNormal,
        color: 0xf7ca36,
        emissive: 0x3b2a04,
        roughness: 0.32,
        metalness: 0.26,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffea00 });
      const tongueMat = new THREE.MeshBasicMaterial({ color: 0xff1e42 });
      bodyMaterials.push(blueScaleMat, goldBandMat);
      eyeMaterials.push(eyeMat);

      // Continuous coiled & rearing sinuous cobra body!
      const bodyPts: THREE.Vector3[] = [];
      for (let k = 0; k <= 16; k++) {
        const t = k / 16;
        if (t < 0.45) {
          // Coiled muscular base on forest floor
          const a = (t / 0.45) * Math.PI * 2.2;
          const r = 0.92 - t * 0.55;
          bodyPts.push(new THREE.Vector3(Math.cos(a) * r, 0.22 + t * 0.6, Math.sin(a) * r));
        } else {
          // Graceful S-curved rearing torso rising to 3m tall!
          const u = (t - 0.45) / 0.55;
          bodyPts.push(
            new THREE.Vector3(
              Math.sin(u * Math.PI * 1.4) * 0.38 + u * 0.25,
              0.48 + u * 2.65,
              Math.cos(u * Math.PI * 1.4) * 0.14
            )
          );
        }
      }
      const cobraBodyGeo = createTaperedSplineTube(
        bodyPts,
        36,
        12,
        (t) => (t < 0.12 ? 0.14 + t * 1.8 : 0.36 - t * 0.12),
        10
      );
      const cobraMesh = new THREE.Mesh(cobraBodyGeo, blueScaleMat);
      cobraMesh.castShadow = true;
      mesh.add(cobraMesh);

      // Gold dorsal banding rings along the rearing neck
      for (let b = 0; b < 5; b++) {
        const band = new THREE.Mesh(new THREE.TorusGeometry(0.28 - b * 0.015, 0.048, 6, 14), goldBandMat);
        band.rotation.x = Math.PI / 2;
        band.position.set(0.22 + Math.sin(b * 0.8) * 0.15, 0.95 + b * 0.38, 0);
        mesh.add(band);
        limbs.push(band);
      }

      // Flared anatomical cobra hood + angular viper head + fangs + forked tongue
      const headGroup = new THREE.Group();
      headGroup.position.set(0.32, 3.12, 0);

      const hoodShape = new THREE.Shape();
      hoodShape.moveTo(0, -0.95);
      hoodShape.bezierCurveTo(0.85, -0.65, 0.92, 0.15, 0.38, 0.45);
      hoodShape.lineTo(0, 0.52);
      hoodShape.lineTo(-0.38, 0.45);
      hoodShape.bezierCurveTo(-0.92, 0.15, -0.85, -0.65, 0, -0.95);
      const hoodGeo = new THREE.ExtrudeGeometry(hoodShape, {
        depth: 0.16,
        bevelEnabled: true,
        bevelThickness: 0.06,
        bevelSize: 0.05,
        bevelSegments: 3,
      });
      hoodGeo.center();
      const hoodMesh = new THREE.Mesh(hoodGeo, blueScaleMat);
      hoodMesh.rotation.y = Math.PI / 2;
      hoodMesh.position.set(-0.14, -0.32, 0);
      headGroup.add(hoodMesh);

      const hoodInner = new THREE.Mesh(hoodGeo, goldBandMat);
      hoodInner.rotation.y = Math.PI / 2;
      hoodInner.scale.set(0.76, 0.84, 0.9);
      hoodInner.position.set(-0.04, -0.32, 0);
      headGroup.add(hoodInner);

      const viperHead = createLatheMesh(
        [
          [0.06, 0.65],
          [0.24, 0.25],
          [0.32, -0.15],
          [0.18, -0.35],
        ],
        8,
        blueScaleMat
      );
      viperHead.rotation.z = -Math.PI / 2;
      viperHead.scale.set(0.62, 1.0, 0.92);
      viperHead.position.set(0.28, 0.18, 0);
      headGroup.add(viperHead);

      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.075, 8, 8), eyeMat);
        eye.position.set(0.45, 0.26, s * 0.2);
        headGroup.add(eye);
        const fang = new THREE.Mesh(new THREE.ConeGeometry(0.032, 0.2, 5), new THREE.MeshBasicMaterial({ color: 0xffffff }));
        fang.rotation.z = Math.PI;
        fang.position.set(0.68, 0.04, s * 0.11);
        headGroup.add(fang);
      }

      const tongue = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.03, 0.05), tongueMat);
      tongue.position.set(0.84, 0.1, 0);
      headGroup.add(tongue);

      mesh.add(headGroup);
      headNode = headGroup;

      x = spawnSide * (9.5 + Math.random() * 4.5);
      y = 0;
      vx = -spawnSide * (1.85 + Math.random() * 0.6) * speedMult;
      radius = 1.15;
    } else if (kind === 'demogorgon') {
      // ===== AAA ABYSSAL DEMON KING — THE DEMOGORGON =====
      const demonSkinMat = new THREE.MeshStandardMaterial({
        color: 0x734620,
        normalMap: this.textures.barkNormal,
        normalScale: new THREE.Vector2(1.8, 1.8),
        roughness: 0.48,
        metalness: 0.22,
      });
      const obsidianMat = new THREE.MeshStandardMaterial({
        color: 0x1c1514,
        normalMap: this.textures.scaleNormal,
        roughness: 0.36,
        metalness: 0.55,
      });
      const hornMat = new THREE.MeshStandardMaterial({
        color: 0xead7a0,
        normalMap: this.textures.barkNormal,
        roughness: 0.38,
      });
      const wingMat = new THREE.MeshStandardMaterial({
        map: this.textures.wingMap,
        color: 0x3b1b12,
        roughness: 0.65,
        transparent: true,
        opacity: 0.94,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffd500 });
      bodyMaterials.push(demonSkinMat, obsidianMat, wingMat);
      eyeMaterials.push(eyeMat);

      // Sculpted powerful digitigrade hooved demon legs
      for (const s of [-1, 1]) {
        const legGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0, 2.05, s * 0.52),
            new THREE.Vector3(0.32, 1.35, s * 0.62),
            new THREE.Vector3(-0.18, 0.65, s * 0.58),
            new THREE.Vector3(0.15, 0.0, s * 0.56),
          ],
          12,
          10,
          (t) => 0.44 * (1 - t * 0.42)
        );
        const legMesh = new THREE.Mesh(legGeo, obsidianMat);
        legMesh.castShadow = true;
        mesh.add(legMesh);
        limbs.push(legMesh);
      }

      // Broad heavily muscled V-tapered Abyssal torso
      const torso = createLatheMesh(
        [
          [0.64, 1.75],
          [0.72, 2.15], // waist
          [1.08, 2.95], // ribs
          [1.36, 3.68], // massive shoulders
          [0.72, 4.1],
        ],
        16,
        demonSkinMat,
        6,
        0.06
      );
      torso.scale.set(0.84, 1, 1.15);
      mesh.add(torso);

      // Sculpted pectoral armor plates & muscular clawed arms
      for (const s of [-1, 1]) {
        const armGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.05, 3.65, s * 1.18),
            new THREE.Vector3(0.45, 2.95, s * 1.55),
            new THREE.Vector3(1.15, 2.55, s * 1.35),
          ],
          12,
          9,
          (t) => 0.36 * (1 - t * 0.36)
        );
        const arm = new THREE.Mesh(armGeo, demonSkinMat);
        arm.castShadow = true;
        mesh.add(arm);
        limbs.push(arm);

        // Long razor claws
        for (let cl = -1; cl <= 1; cl++) {
          const claw = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.45, 5), hornMat);
          claw.rotation.z = -1.25;
          claw.position.set(1.38, 2.48 + cl * 0.1, s * (1.3 + cl * 0.12));
          mesh.add(claw);
        }
      }

      // Horned Roaring Demon Skull + Glowing Molten Weak-Spot Crest!
      const headGroup = new THREE.Group();
      headGroup.position.set(0.32, 4.42, 0);

      const skull = createLatheMesh(
        [
          [0.18, -0.52],
          [0.48, -0.18],
          [0.64, 0.2],
          [0.54, 0.56],
          [0.2, 0.72],
        ],
        14,
        demonSkinMat,
        6,
        0.07
      );
      skull.scale.set(1.12, 1.0, 0.92);
      headGroup.add(skull);

      for (const s of [-1, 1]) {
        // Colossal sweeping ridged bull horns!
        const hornGeo = createTaperedSplineTube(
          [
            new THREE.Vector3(0.0, 0.38, s * 0.44),
            new THREE.Vector3(0.18, 0.95, s * 1.18),
            new THREE.Vector3(0.55, 1.65, s * 1.38),
            new THREE.Vector3(0.92, 2.05, s * 0.92),
          ],
          14,
          8,
          (t) => 0.22 * (1 - t * 0.88)
        );
        headGroup.add(new THREE.Mesh(hornGeo, hornMat));

        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.115, 8, 8), eyeMat);
        eye.position.set(0.62, 0.14, s * 0.24);
        headGroup.add(eye);
      }

      // Glowing crimson-gold weak spot sigil right between the eyes!
      const browSigil = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.18, 0),
        new THREE.MeshBasicMaterial({ color: 0xff3b30 })
      );
      browSigil.position.set(0.7, 0.24, 0);
      headGroup.add(browSigil);

      mesh.add(headGroup);
      headNode = headGroup;

      // Colossal Ribbed Bat-Demon Wings spanning the clearing!
      for (const s of [-1, 1]) {
        const wingPivot = new THREE.Group();
        wingPivot.position.set(-0.42, 3.65, s * 0.72);
        const wingBone = createTaperedSplineTube(
          [
            new THREE.Vector3(0, 0, 0),
            new THREE.Vector3(-0.6, 1.85, s * 1.1),
            new THREE.Vector3(-2.4, 2.85, s * 2.1),
          ],
          12,
          7,
          (t) => 0.16 * (1 - t * 0.65)
        );
        wingPivot.add(new THREE.Mesh(wingBone, obsidianMat));

        const wingMesh = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 3.8), wingMat);
        wingMesh.position.set(-1.6, 1.2, s * 1.05);
        wingMesh.rotation.y = s * 0.48;
        wingPivot.add(wingMesh);
        mesh.add(wingPivot);
        wings.push(wingPivot);
      }

      x = spawnSide * 10.5;
      y = 0.2;
      baseY = 0.2;
      vx = -spawnSide * 1.4 * speedMult;
      radius = 1.78;
      hp = demogorgonHp;
    }

    const dir: -1 | 1 = spawnSide > 0 ? -1 : 1;
    mesh.position.set(x, y, 0);
    mesh.rotation.y = dir === 1 ? 0 : Math.PI;

    return {
      id,
      kind,
      mesh,
      x,
      y,
      z: 0,
      vx,
      vy,
      dir,
      hp,
      maxHp: hp,
      age: 0,
      animPhase: Math.random() * Math.PI * 2,
      attackCooldown: 1.6 + Math.random() * 1.4,
      cycleCount: 0,
      hitFlashTimer: 0,
      radius,
      limbs,
      wings,
      headNode,
      bodyMaterials,
      eyeMaterials,
      baseY,
      stateTimer: 0,
      isDying: false,
      deathAge: 0,
    };
  }

  public createArrowMesh(): THREE.Group {
    const g = new THREE.Group();
    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.02, 0.02, 1.28, 6),
      new THREE.MeshStandardMaterial({ color: 0xdcb982, roughness: 0.48 })
    );
    shaft.rotation.z = Math.PI / 2;
    g.add(shaft);

    const tip = new THREE.Mesh(
      new THREE.ConeGeometry(0.062, 0.24, 4),
      new THREE.MeshStandardMaterial({
        color: 0xf4f9ff,
        metalness: 0.92,
        roughness: 0.18,
        emissive: 0x6088b8,
        emissiveIntensity: 0.65,
      })
    );
    tip.rotation.z = -Math.PI / 2;
    tip.position.x = 0.7;
    g.add(tip);

    const fletchWhite = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const fletchRed = new THREE.MeshBasicMaterial({ color: 0xdc2626 });
    const f1 = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.012), fletchWhite);
    f1.position.x = -0.5;
    const f2 = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.012, 0.14), fletchRed);
    f2.position.x = -0.5;
    g.add(f1, f2);
    return g;
  }

  public createEnemyProjectile(kind: 'fire' | 'venom' | 'bolt'): THREE.Group {
    const g = new THREE.Group();
    const color = kind === 'fire' ? 0xff6a00 : kind === 'venom' ? 0xa3e635 : 0x93c5fd;
    const coreColor = kind === 'fire' ? 0xfff08a : kind === 'venom' ? 0xecfccb : 0xffffff;
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(kind === 'fire' ? 0.34 : 0.24, 10, 10),
      new THREE.MeshBasicMaterial({ color: coreColor })
    );
    g.add(core);

    const glow = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: this.textures.softGlowMap,
        color,
        transparent: true,
        opacity: 0.92,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    glow.scale.set(kind === 'fire' ? 2.4 : 1.6, kind === 'fire' ? 2.4 : 1.6, 1);
    g.add(glow);

    const light = new THREE.PointLight(color, kind === 'fire' ? 2.8 : 1.6, 8);
    g.add(light);
    return g;
  }

  public createBurst(
    scene: THREE.Scene,
    pos: THREE.Vector3,
    colorHex: number,
    count: number,
    speed: number,
    gravity: number,
    maxAge = 0.75
  ): BurstParticle {
    const positions = new Float32Array(count * 3);
    const velocities = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      positions[i * 3] = pos.x;
      positions[i * 3 + 1] = pos.y;
      positions[i * 3 + 2] = pos.z;
      const a = Math.random() * Math.PI * 2;
      const elev = (Math.random() - 0.2) * Math.PI;
      const sp = speed * (0.35 + Math.random() * 0.85);
      velocities[i * 3] = Math.cos(a) * Math.cos(elev) * sp;
      velocities[i * 3 + 1] = Math.sin(elev) * sp + 1.5;
      velocities[i * 3 + 2] = Math.sin(a) * Math.cos(elev) * sp * 0.5;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      map: this.textures.softGlowMap,
      color: colorHex,
      size: 0.44,
      transparent: true,
      opacity: 1,
      blending: colorHex === 0xb91c1c ? THREE.NormalBlending : THREE.AdditiveBlending,
      depthWrite: false,
    });
    const points = new THREE.Points(geo, mat);
    scene.add(points);
    return { points, velocities, age: 0, maxAge, gravity };
  }
}
