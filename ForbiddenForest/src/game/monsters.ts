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
  x: number; // Position relative to archer/screen X (shifted when archer runs!)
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
  // Special animation handles
  limbs: THREE.Object3D[];
  wings: THREE.Object3D[];
  headNode?: THREE.Object3D;
  bodyMaterials: THREE.MeshStandardMaterial[];
  eyeMaterials: THREE.MeshBasicMaterial[];
  // For leaping frogs / swooping wasps / wyrms / demogorgon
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

export class MonsterFactory {
  private readonly textures: ProceduralTextureSet;

  constructor(textures: ProceduralTextureSet) {
    this.textures = textures;
  }

  public createMonster(kind: MonsterKind, spawnSide: -1 | 1, speedMult: number, demogorgonHp = 3): MonsterEntity {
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
      const chitinMat = new THREE.MeshStandardMaterial({
        color: 0x161418,
        roughness: 0.36,
        metalness: 0.25,
      });
      const furMat = new THREE.MeshStandardMaterial({
        color: 0x2a1d19,
        roughness: 0.85,
      });
      const redMarkMat = new THREE.MeshStandardMaterial({
        color: 0xa81616,
        emissive: 0x450606,
        roughness: 0.4,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff2222 });
      bodyMaterials.push(chitinMat, furMat);
      eyeMaterials.push(eyeMat);

      // Abdomen
      const abdomen = new THREE.Mesh(new THREE.SphereGeometry(0.62, 14, 12), furMat);
      abdomen.scale.set(1.3, 0.9, 1.0);
      abdomen.position.set(-0.52, 0.62, 0);
      abdomen.castShadow = true;
      mesh.add(abdomen);

      const hourglass = new THREE.Mesh(new THREE.OctahedronGeometry(0.2, 0), redMarkMat);
      hourglass.position.set(-0.58, 1.12, 0);
      mesh.add(hourglass);

      // Cephalothorax
      const thorax = new THREE.Mesh(new THREE.SphereGeometry(0.42, 12, 10), chitinMat);
      thorax.position.set(0.32, 0.54, 0);
      thorax.castShadow = true;
      mesh.add(thorax);

      // Cluster of glistening ruby eyes & fangs
      for (let e = 0; e < 6; e++) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.045, 6, 6), eyeMat);
        eye.position.set(0.68, 0.62 + (e % 2) * 0.08, (e - 2.5) * 0.075);
        mesh.add(eye);
      }
      for (const s of [-1, 1]) {
        const fang = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.28, 6), chitinMat);
        fang.position.set(0.72, 0.38, s * 0.14);
        fang.rotation.z = -0.35;
        mesh.add(fang);
      }

      // 8 articulated spider legs
      for (let side of [-1, 1]) {
        for (let i = 0; i < 4; i++) {
          const legPivot = new THREE.Group();
          legPivot.position.set(0.25 - i * 0.22, 0.54, side * 0.34);

          const femur = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.055, 0.72, 6), chitinMat);
          femur.position.set(0, 0.24, side * 0.28);
          femur.rotation.x = side * 0.95;
          legPivot.add(femur);

          const tibia = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.042, 0.92, 6), chitinMat);
          tibia.position.set(0, -0.05, side * 0.74);
          tibia.rotation.x = -side * 0.32;
          legPivot.add(tibia);

          legPivot.rotation.y = (1.5 - i) * 0.34 * side;
          mesh.add(legPivot);
          limbs.push(legPivot);
        }
      }

      y = 0;
      vx = -spawnSide * (4.6 + Math.random() * 1.4) * speedMult;
      radius = 0.95;
    } else if (kind === 'wasp') {
      const yellowMat = new THREE.MeshStandardMaterial({
        color: 0xf4c41c,
        emissive: 0x3b2a00,
        roughness: 0.34,
        metalness: 0.2,
      });
      const blackMat = new THREE.MeshStandardMaterial({
        color: 0x151518,
        roughness: 0.3,
        metalness: 0.35,
      });
      const wingMat = new THREE.MeshStandardMaterial({
        color: 0xdbeeff,
        roughness: 0.15,
        metalness: 0.3,
        transparent: true,
        opacity: 0.56,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff6b00 });
      bodyMaterials.push(yellowMat, blackMat);
      eyeMaterials.push(eyeMat);

      // Segmented banded abdomen
      for (let s = 0; s < 5; s++) {
        const seg = new THREE.Mesh(
          new THREE.SphereGeometry(0.36 - s * 0.045, 10, 10),
          s % 2 === 0 ? yellowMat : blackMat
        );
        seg.position.set(-0.35 - s * 0.22, -s * 0.04, 0);
        seg.scale.set(1.1, 0.85, 0.85);
        seg.castShadow = true;
        mesh.add(seg);
      }

      // Sharp stinger
      const stinger = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.42, 6), blackMat);
      stinger.rotation.z = Math.PI / 2 + 0.25;
      stinger.position.set(-1.45, -0.22, 0);
      mesh.add(stinger);

      // Thorax & head
      const thorax = new THREE.Mesh(new THREE.SphereGeometry(0.35, 10, 10), blackMat);
      thorax.position.set(0.18, 0.08, 0);
      mesh.add(thorax);

      const head = new THREE.Mesh(new THREE.SphereGeometry(0.28, 10, 10), yellowMat);
      head.position.set(0.56, 0.02, 0);
      mesh.add(head);
      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 8), eyeMat);
        eye.position.set(0.68, 0.08, s * 0.16);
        mesh.add(eye);
      }

      // Translucent iridescent wings
      for (const s of [-1, 1]) {
        const wingPivot = new THREE.Group();
        wingPivot.position.set(0.15, 0.32, s * 0.18);
        const wingGeo = new THREE.PlaneGeometry(1.15, 0.45);
        wingGeo.translate(-0.2, 0, s * 0.45);
        const wingMesh = new THREE.Mesh(wingGeo, wingMat);
        wingMesh.rotation.x = Math.PI / 2;
        wingPivot.add(wingMesh);
        mesh.add(wingPivot);
        wings.push(wingPivot);
      }

      y = 4.4 + Math.random() * 3.4;
      baseY = y;
      vx = -spawnSide * (5.2 + Math.random() * 1.6) * speedMult;
      radius = 0.85;
    } else if (kind === 'frog') {
      const skinMat = new THREE.MeshStandardMaterial({
        color: 0x5c4328,
        bumpMap: this.textures.groundBump,
        bumpScale: 0.12,
        roughness: 0.28,
        metalness: 0.12,
      });
      const bellyMat = new THREE.MeshStandardMaterial({
        color: 0x8e7c4b,
        roughness: 0.42,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffee22 });
      bodyMaterials.push(skinMat, bellyMat);
      eyeMaterials.push(eyeMat);

      const body = new THREE.Mesh(new THREE.SphereGeometry(0.68, 14, 12), skinMat);
      body.scale.set(1.25, 0.78, 1.05);
      body.position.set(0, 0.52, 0);
      body.castShadow = true;
      mesh.add(body);

      const throat = new THREE.Mesh(new THREE.SphereGeometry(0.45, 10, 10), bellyMat);
      throat.position.set(0.36, 0.34, 0);
      mesh.add(throat);

      // Iconic bulging yellow eyes from the C64 video!
      for (const s of [-1, 1]) {
        const eyeDome = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 10), skinMat);
        eyeDome.position.set(0.42, 0.94, s * 0.3);
        mesh.add(eyeDome);
        const eyeGlow = new THREE.Mesh(new THREE.SphereGeometry(0.13, 8, 8), eyeMat);
        eyeGlow.position.set(0.52, 0.96, s * 0.32);
        mesh.add(eyeGlow);

        // Muscular hind legs
        const legPivot = new THREE.Group();
        legPivot.position.set(-0.4, 0.42, s * 0.45);
        const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.56, 6, 8), skinMat);
        thigh.rotation.z = 0.65;
        thigh.position.set(-0.22, -0.1, 0);
        legPivot.add(thigh);
        const foot = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.1, 0.32), skinMat);
        foot.position.set(-0.3, -0.38, 0);
        legPivot.add(foot);
        mesh.add(legPivot);
        limbs.push(legPivot);
      }

      // Frogs drop from upper forest canopy or leap across ground!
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
      radius = 0.92;
    } else if (kind === 'wyrm') {
      // Winged fire-breathing Wyrm/Dragon — ONLY HEADSHOT KILLS (body hits score points)!
      const dragonMat = new THREE.MeshStandardMaterial({
        map: this.textures.scaleMap,
        bumpMap: this.textures.scaleBump,
        bumpScale: 0.2,
        color: 0xb8341c,
        roughness: 0.45,
        metalness: 0.18,
      });
      const bellyMat = new THREE.MeshStandardMaterial({
        color: 0xd99b2e,
        roughness: 0.5,
      });
      const wingMat = new THREE.MeshStandardMaterial({
        color: 0x7a1c12,
        roughness: 0.65,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffea00 });
      bodyMaterials.push(dragonMat, bellyMat);
      eyeMaterials.push(eyeMat);

      // Scaled serpentine torso + trailing tail
      const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.58, 1.8, 8, 12), dragonMat);
      torso.rotation.z = Math.PI / 2;
      torso.castShadow = true;
      mesh.add(torso);

      const underbelly = new THREE.Mesh(new THREE.CapsuleGeometry(0.45, 1.5, 6, 10), bellyMat);
      underbelly.rotation.z = Math.PI / 2;
      underbelly.position.y = -0.22;
      mesh.add(underbelly);

      // Tapered tail segments
      for (let t = 0; t < 4; t++) {
        const seg = new THREE.Mesh(
          new THREE.ConeGeometry(0.42 - t * 0.08, 0.95, 8),
          dragonMat
        );
        seg.rotation.z = Math.PI / 2;
        seg.position.set(-1.35 - t * 0.68, Math.sin(t * 0.8) * 0.2, 0);
        mesh.add(seg);
        limbs.push(seg);
      }

      // Articulated dragon head (the lethal target!)
      const headGroup = new THREE.Group();
      headGroup.position.set(1.65, 0.35, 0);
      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.42, 0.95, 8), dragonMat);
      neck.rotation.z = -1.05;
      neck.position.set(-0.4, -0.15, 0);
      headGroup.add(neck);

      const skull = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.56, 0.62), dragonMat);
      skull.position.set(0.25, 0.08, 0);
      skull.castShadow = true;
      headGroup.add(skull);

      const snout = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.85, 6), dragonMat);
      snout.rotation.z = -Math.PI / 2;
      snout.position.set(0.95, 0.02, 0);
      headGroup.add(snout);

      for (const s of [-1, 1]) {
        const horn = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.65, 6), bellyMat);
        horn.position.set(-0.08, 0.46, s * 0.22);
        horn.rotation.z = 0.65;
        headGroup.add(horn);

        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.09, 8, 8), eyeMat);
        eye.position.set(0.55, 0.2, s * 0.28);
        headGroup.add(eye);
      }

      mesh.add(headGroup);
      headNode = headGroup;

      // Sweeping leathery dragon wings
      for (const s of [-1, 1]) {
        const wingPivot = new THREE.Group();
        wingPivot.position.set(0.1, 0.42, s * 0.42);
        const wingShape = new THREE.Shape();
        wingShape.moveTo(0, 0);
        wingShape.lineTo(0.8, 2.2);
        wingShape.lineTo(-0.4, 2.5);
        wingShape.lineTo(-1.3, 1.8);
        wingShape.lineTo(-1.8, 0.6);
        wingShape.lineTo(-0.4, 0.3);
        wingShape.closePath();
        const wingGeo = new THREE.ShapeGeometry(wingShape);
        const wingMesh = new THREE.Mesh(wingGeo, wingMat);
        wingMesh.rotation.x = s * 0.5;
        wingMesh.scale.z = s;
        wingPivot.add(wingMesh);
        mesh.add(wingPivot);
        wings.push(wingPivot);
      }

      y = 5.6 + Math.random() * 2.2;
      baseY = y;
      vx = -spawnSide * (3.6 + Math.random() * 0.8) * speedMult;
      radius = 1.45;
      hp = 1;
    } else if (kind === 'skeleton') {
      const boneMat = new THREE.MeshStandardMaterial({
        color: 0xe6e1d3,
        roughness: 0.62,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0x55ff88 });
      const spearMat = new THREE.MeshStandardMaterial({ color: 0x5b4636, roughness: 0.85 });
      const bladeMat = new THREE.MeshStandardMaterial({ color: 0xc2cbd4, metalness: 0.85, roughness: 0.25 });
      bodyMaterials.push(boneMat);
      eyeMaterials.push(eyeMat);

      // Spine & ribcage
      const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.95, 6), boneMat);
      spine.position.y = 1.38;
      mesh.add(spine);
      for (let r = 0; r < 4; r++) {
        const rib = new THREE.Mesh(new THREE.TorusGeometry(0.24 - r * 0.02, 0.035, 5, 10), boneMat);
        rib.rotation.x = Math.PI / 2;
        rib.position.y = 1.72 - r * 0.14;
        mesh.add(rib);
      }

      // Skull
      const skull = new THREE.Mesh(new THREE.SphereGeometry(0.24, 12, 10), boneMat);
      skull.position.y = 2.1;
      skull.castShadow = true;
      mesh.add(skull);
      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.05, 6, 6), eyeMat);
        eye.position.set(0.18, 2.12, s * 0.08);
        mesh.add(eye);
      }

      // Bony legs
      for (const s of [-1, 1]) {
        const legPivot = new THREE.Group();
        legPivot.position.set(0, 0.95, s * 0.16);
        const legBone = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.045, 0.95, 6), boneMat);
        legBone.position.y = -0.46;
        legBone.castShadow = true;
        legPivot.add(legBone);
        mesh.add(legPivot);
        limbs.push(legPivot);
      }

      // Spear arm
      const armPivot = new THREE.Group();
      armPivot.position.set(0.1, 1.72, 0.26);
      const armBone = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.04, 0.65, 6), boneMat);
      armBone.rotation.z = -1.2;
      armBone.position.set(0.3, -0.05, 0);
      armPivot.add(armBone);
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.85, 6), spearMat);
      shaft.rotation.z = Math.PI / 2;
      shaft.position.set(0.65, -0.05, 0);
      armPivot.add(shaft);
      const tip = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.34, 4), bladeMat);
      tip.rotation.z = -Math.PI / 2;
      tip.position.set(1.65, -0.05, 0);
      armPivot.add(tip);
      mesh.add(armPivot);
      limbs.push(armPivot);

      y = 0;
      vx = -spawnSide * (3.1 + Math.random() * 0.9) * speedMult;
      radius = 0.88;
    } else if (kind === 'phantom') {
      // Iconic translucent pink-violet C64 Forbidden Forest Phantom!
      const ghostMat = new THREE.MeshStandardMaterial({
        color: 0xe879b9,
        emissive: 0x9d2b7a,
        emissiveIntensity: 0.72,
        roughness: 0.35,
        transparent: true,
        opacity: 0.72,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      bodyMaterials.push(ghostMat);
      eyeMaterials.push(eyeMat);

      const robe = new THREE.Mesh(new THREE.ConeGeometry(0.85, 2.7, 14, 4, true), ghostMat);
      robe.position.y = 1.35;
      mesh.add(robe);

      const hood = new THREE.Mesh(new THREE.SphereGeometry(0.46, 14, 12), ghostMat);
      hood.position.y = 2.65;
      mesh.add(hood);

      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.08, 8, 8), eyeMat);
        eye.position.set(0.36, 2.7, s * 0.16);
        mesh.add(eye);

        const arm = new THREE.Mesh(new THREE.ConeGeometry(0.18, 1.15, 8), ghostMat);
        arm.position.set(0.45, 1.95, s * 0.42);
        arm.rotation.z = -1.1;
        mesh.add(arm);
        limbs.push(arm);
      }

      y = 2.0 + Math.random() * 2.4;
      baseY = y;
      vx = -spawnSide * (2.8 + Math.random() * 1.1) * speedMult;
      radius = 1.1;
    } else if (kind === 'snake') {
      // Giant blue-and-gold striped Hooded Cobra (from the video!)
      const blueScaleMat = new THREE.MeshStandardMaterial({
        map: this.textures.scaleMap,
        bumpMap: this.textures.scaleBump,
        bumpScale: 0.22,
        color: 0x2563c4,
        roughness: 0.35,
        metalness: 0.15,
      });
      const goldBandMat = new THREE.MeshStandardMaterial({
        color: 0xf4c735,
        emissive: 0x3b2d04,
        roughness: 0.38,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffea00 });
      const tongueMat = new THREE.MeshBasicMaterial({ color: 0xff2244 });
      bodyMaterials.push(blueScaleMat, goldBandMat);
      eyeMaterials.push(eyeMat);

      // Coiled base & rising S-curved neck segments
      const coil = new THREE.Mesh(new THREE.TorusGeometry(0.85, 0.32, 10, 20), blueScaleMat);
      coil.rotation.x = Math.PI / 2;
      coil.position.y = 0.28;
      coil.castShadow = true;
      mesh.add(coil);

      for (let s = 0; s < 6; s++) {
        const seg = new THREE.Mesh(
          new THREE.SphereGeometry(0.36 - s * 0.025, 10, 10),
          s % 2 === 0 ? blueScaleMat : goldBandMat
        );
        seg.position.set(Math.sin(s * 0.55) * 0.28, 0.55 + s * 0.42, 0);
        seg.castShadow = true;
        mesh.add(seg);
        limbs.push(seg);
      }

      // Flared cobra hood & head
      const headGroup = new THREE.Group();
      headGroup.position.set(0.25, 3.05, 0);

      const hood = new THREE.Mesh(new THREE.SphereGeometry(0.68, 12, 10), blueScaleMat);
      hood.scale.set(0.32, 1.15, 1.28);
      hood.position.set(-0.18, -0.25, 0);
      headGroup.add(hood);

      const hoodGold = new THREE.Mesh(new THREE.SphereGeometry(0.54, 10, 10), goldBandMat);
      hoodGold.scale.set(0.34, 0.95, 0.95);
      hoodGold.position.set(-0.1, -0.25, 0);
      headGroup.add(hoodGold);

      const head = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.36, 0.48), blueScaleMat);
      head.position.set(0.25, 0.14, 0);
      headGroup.add(head);

      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.075, 8, 8), eyeMat);
        eye.position.set(0.45, 0.24, s * 0.2);
        headGroup.add(eye);
      }

      const tongue = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.04, 0.06), tongueMat);
      tongue.position.set(0.75, 0.06, 0);
      headGroup.add(tongue);

      mesh.add(headGroup);
      headNode = headGroup;

      x = spawnSide * (9.5 + Math.random() * 4.5);
      y = 0;
      vx = -spawnSide * (1.85 + Math.random() * 0.6) * speedMult;
      radius = 1.15;
    } else if (kind === 'demogorgon') {
      // THE DEMOGORGON — Towering Horned Winged Forest King (Final Boss!)
      const demonSkinMat = new THREE.MeshStandardMaterial({
        color: 0x6b451c,
        bumpMap: this.textures.barkBump,
        bumpScale: 0.18,
        roughness: 0.55,
        metalness: 0.18,
      });
      const darkArmorMat = new THREE.MeshStandardMaterial({
        color: 0x1d1614,
        roughness: 0.45,
        metalness: 0.4,
      });
      const hornMat = new THREE.MeshStandardMaterial({
        color: 0xe6d39c,
        roughness: 0.4,
      });
      const wingMat = new THREE.MeshStandardMaterial({
        color: 0x2b1812,
        roughness: 0.72,
        side: THREE.DoubleSide,
      });
      const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffd000 });
      bodyMaterials.push(demonSkinMat, darkArmorMat, wingMat);
      eyeMaterials.push(eyeMat);

      // Powerful legs
      for (const s of [-1, 1]) {
        const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.36, 1.5, 6, 10), darkArmorMat);
        leg.position.set(0, 1.0, s * 0.58);
        leg.castShadow = true;
        mesh.add(leg);
        limbs.push(leg);
      }

      // Broad demonic torso
      const torso = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 0.78, 2.25, 12), demonSkinMat);
      torso.position.y = 2.85;
      torso.castShadow = true;
      mesh.add(torso);

      // Clawed arms
      for (const s of [-1, 1]) {
        const arm = new THREE.Mesh(new THREE.CapsuleGeometry(0.28, 1.5, 6, 8), demonSkinMat);
        arm.position.set(0.45, 3.05, s * 1.25);
        arm.rotation.z = -0.65;
        mesh.add(arm);
        limbs.push(arm);
      }

      // Bull-horned demonic head + glaring golden weak-spot brow!
      const headGroup = new THREE.Group();
      headGroup.position.set(0.25, 4.35, 0);
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.66, 14, 12), demonSkinMat);
      headGroup.add(head);

      for (const s of [-1, 1]) {
        // Massive curving bull horns
        const hornCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(0, 0.25, s * 0.45),
          new THREE.Vector3(0.2, 0.85, s * 1.15),
          new THREE.Vector3(0.45, 1.45, s * 0.85),
        ]);
        const horn = new THREE.Mesh(new THREE.TubeGeometry(hornCurve, 12, 0.14, 8, false), hornMat);
        headGroup.add(horn);

        // Glowing golden-amber eyes visible faintly even in darkness!
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.11, 8, 8), eyeMat);
        eye.position.set(0.56, 0.1, s * 0.24);
        headGroup.add(eye);
      }

      // Glowing weak spot between the eyes!
      const browSigil = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.14, 0),
        new THREE.MeshBasicMaterial({ color: 0xff3b30 })
      );
      browSigil.position.set(0.64, 0.18, 0);
      headGroup.add(browSigil);

      mesh.add(headGroup);
      headNode = headGroup;

      // Colossal bat-demon wings
      for (const s of [-1, 1]) {
        const wingPivot = new THREE.Group();
        wingPivot.position.set(-0.35, 3.55, s * 0.72);
        const wShape = new THREE.Shape();
        wShape.moveTo(0, 0);
        wShape.lineTo(0.4, 2.4);
        wShape.lineTo(-1.4, 3.1);
        wShape.lineTo(-2.8, 2.2);
        wShape.lineTo(-3.4, 0.5);
        wShape.lineTo(-2.0, -0.8);
        wShape.lineTo(-0.5, -0.5);
        wShape.closePath();
        const wingMesh = new THREE.Mesh(new THREE.ShapeGeometry(wShape), wingMat);
        wingMesh.rotation.y = s * 0.45;
        wingPivot.add(wingMesh);
        mesh.add(wingPivot);
        wings.push(wingPivot);
      }

      x = spawnSide * 10.5;
      y = 0.2;
      baseY = 0.2;
      vx = -spawnSide * 1.4 * speedMult;
      radius = 1.75;
      hp = demogorgonHp;
    }

    // Face toward the archer (local +X faces movement direction)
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
      new THREE.CylinderGeometry(0.022, 0.022, 1.25, 6),
      new THREE.MeshStandardMaterial({ color: 0xd8b47c, roughness: 0.5 })
    );
    shaft.rotation.z = Math.PI / 2;
    g.add(shaft);

    const tip = new THREE.Mesh(
      new THREE.ConeGeometry(0.06, 0.22, 4),
      new THREE.MeshStandardMaterial({ color: 0xeef6ff, metalness: 0.9, roughness: 0.2, emissive: 0x3b4d66 })
    );
    tip.rotation.z = -Math.PI / 2;
    tip.position.x = 0.68;
    g.add(tip);

    const fletchMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const f1 = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.014), fletchMat);
    f1.position.x = -0.5;
    const f2 = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.014, 0.14), fletchMat);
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
        opacity: 0.9,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    glow.scale.set(kind === 'fire' ? 2.2 : 1.5, kind === 'fire' ? 2.2 : 1.5, 1);
    g.add(glow);

    const light = new THREE.PointLight(color, kind === 'fire' ? 2.6 : 1.5, 7);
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
