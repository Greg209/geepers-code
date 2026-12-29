import * as THREE from 'three';
import { DeathCause } from './types';

export type ArcherAnimState = 'idle' | 'running' | 'aiming' | 'victory_dance' | 'dying';

/**
 * Lifelike 3D articulated medieval archer honoring Paul Norman's iconic C64 sprite:
 * forest-blue hooded tunic, leather belt, white-fletched back quiver, dark trousers,
 * recurve yew longbow with physically animated bowstring, nocked arrow, and classic
 * victory dance & gruesome death animations (including snake skeletal melt!).
 */
export class Archer3D {
  public readonly root = new THREE.Group();
  private readonly bodyGroup = new THREE.Group();
  private readonly upperBody = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly bowPivot = new THREE.Group();
  private readonly bowArm = new THREE.Group();
  private readonly drawArm = new THREE.Group();
  private readonly leftLeg = new THREE.Group();
  private readonly rightLeg = new THREE.Group();

  private readonly bowStringLine: THREE.Line;
  private readonly nockedArrow: THREE.Group;
  private readonly aimGuideLine: THREE.Line;

  // Materials swapped during iconic snake skeletal-melt or wyrm burn deaths
  private readonly tunicMat: THREE.MeshStandardMaterial;
  private readonly skinMat: THREE.MeshStandardMaterial;
  private readonly pantsMat: THREE.MeshStandardMaterial;
  private readonly capeMesh: THREE.Mesh;

  // Physical 3D reserve quivers standing in the mossy foreground (4 quivers, 2 each side!)
  public readonly groundQuiversGroup = new THREE.Group();
  private readonly groundQuivers: THREE.Group[] = [];

  private drawAmount = 0; // 0 relaxed -> 1 fully drawn
  private runCycle = 0;
  private deathTimer = 0;
  private currentDeathCause: DeathCause | null = null;
  private facing: -1 | 1 = 1;
  private aimElevationRad = 0.2;

  constructor() {
    this.tunicMat = new THREE.MeshStandardMaterial({
      color: 0x2556a8,
      roughness: 0.78,
      metalness: 0.05,
    });
    const darkBlueTrimMat = new THREE.MeshStandardMaterial({
      color: 0x16346b,
      roughness: 0.82,
    });
    this.skinMat = new THREE.MeshStandardMaterial({
      color: 0xe6b88a,
      roughness: 0.65,
    });
    this.pantsMat = new THREE.MeshStandardMaterial({
      color: 0x1c1e24,
      roughness: 0.88,
    });
    const leatherMat = new THREE.MeshStandardMaterial({
      color: 0x4c2f1b,
      roughness: 0.72,
    });
    const woodMat = new THREE.MeshStandardMaterial({
      color: 0xc9a36a,
      roughness: 0.55,
    });
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0xdce4ee,
      roughness: 0.25,
      metalness: 0.85,
    });
    const featherMat = new THREE.MeshStandardMaterial({
      color: 0xf4f6f8,
      roughness: 0.6,
    });

    this.root.add(this.bodyGroup);

    // Legs (pivoted at hip y = 1.0)
    const buildLeg = (): THREE.Group => {
      const leg = new THREE.Group();
      const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.145, 0.42, 6, 10), this.pantsMat);
      thigh.position.y = -0.26;
      thigh.castShadow = true;
      leg.add(thigh);

      const shin = new THREE.Mesh(new THREE.CapsuleGeometry(0.12, 0.4, 6, 10), leatherMat);
      shin.position.y = -0.68;
      shin.castShadow = true;
      leg.add(shin);

      const boot = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.16, 0.38), leatherMat);
      boot.position.set(0, -0.92, 0.08);
      boot.castShadow = true;
      leg.add(boot);
      return leg;
    };

    this.leftLeg = buildLeg();
    this.leftLeg.position.set(-0.16, 1.0, 0);
    this.bodyGroup.add(this.leftLeg);

    this.rightLeg = buildLeg();
    this.rightLeg.position.set(0.16, 1.0, 0);
    this.bodyGroup.add(this.rightLeg);

    // Upper body pivot at waist (y = 1.02)
    this.upperBody.position.set(0, 1.02, 0);
    this.bodyGroup.add(this.upperBody);

    // Tunic torso & skirt flare
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.29, 0.78, 12), this.tunicMat);
    torso.position.y = 0.42;
    torso.castShadow = true;
    this.upperBody.add(torso);

    const tunicSkirt = new THREE.Mesh(new THREE.ConeGeometry(0.36, 0.42, 12, 1, true), this.tunicMat);
    tunicSkirt.position.y = 0.04;
    tunicSkirt.castShadow = true;
    this.upperBody.add(tunicSkirt);

    // Leather belt + brass buckle
    const belt = new THREE.Mesh(new THREE.CylinderGeometry(0.285, 0.295, 0.12, 12), leatherMat);
    belt.position.y = 0.14;
    this.upperBody.add(belt);
    const buckle = new THREE.Mesh(
      new THREE.BoxGeometry(0.12, 0.12, 0.08),
      new THREE.MeshStandardMaterial({ color: 0xd4a448, metalness: 0.75, roughness: 0.3 })
    );
    buckle.position.set(0, 0.14, 0.28);
    this.upperBody.add(buckle);

    // Shoulder mantle / hooded cloak drape
    const capeGeo = new THREE.ConeGeometry(0.39, 0.92, 10, 1, true, Math.PI * 0.55, Math.PI * 0.9);
    this.capeMesh = new THREE.Mesh(capeGeo, darkBlueTrimMat);
    this.capeMesh.position.set(0, 0.42, -0.04);
    this.capeMesh.castShadow = true;
    this.upperBody.add(this.capeMesh);

    // Back Quiver with feathered arrow tips poking out
    const quiverGroup = new THREE.Group();
    const quiverTube = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.075, 0.68, 10), featherMat);
    quiverTube.castShadow = true;
    quiverGroup.add(quiverTube);
    const quiverRim = new THREE.Mesh(new THREE.TorusGeometry(0.095, 0.02, 6, 12), leatherMat);
    quiverRim.rotation.x = Math.PI / 2;
    quiverRim.position.y = 0.34;
    quiverGroup.add(quiverRim);
    for (let i = 0; i < 4; i++) {
      const fletch = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.14, 4), featherMat);
      fletch.position.set((i - 1.5) * 0.035, 0.44, (i % 2 - 0.5) * 0.04);
      quiverGroup.add(fletch);
    }
    quiverGroup.position.set(-0.08, 0.52, -0.28);
    quiverGroup.rotation.z = -0.35;
    quiverGroup.rotation.x = 0.16;
    this.upperBody.add(quiverGroup);

    // Sculpted head + medieval archer hood
    this.headGroup.position.set(0, 0.92, 0.02);
    this.upperBody.add(this.headGroup);

    const head = new THREE.Mesh(new THREE.SphereGeometry(0.2, 14, 12), this.skinMat);
    head.castShadow = true;
    this.headGroup.add(head);

    const hood = new THREE.Mesh(
      new THREE.SphereGeometry(0.235, 14, 12, 0, Math.PI * 2, 0, Math.PI * 0.68),
      this.tunicMat
    );
    hood.rotation.x = -0.25;
    hood.position.set(0, 0.02, -0.02);
    hood.castShadow = true;
    this.headGroup.add(hood);

    const hoodTail = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.36, 8), this.tunicMat);
    hoodTail.position.set(0, 0.14, -0.22);
    hoodTail.rotation.x = -1.1;
    this.headGroup.add(hoodTail);

    // Subtle focused eyes
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x161922 });
    const lEye = new THREE.Mesh(new THREE.SphereGeometry(0.024, 6, 6), eyeMat);
    lEye.position.set(-0.065, 0.02, 0.185);
    const rEye = lEye.clone();
    rEye.position.x = 0.065;
    this.headGroup.add(lEye, rEye);

    // Bow aiming pivot at shoulder height (rotates smoothly with elevation!)
    this.bowPivot.position.set(0, 0.68, 0.08);
    this.upperBody.add(this.bowPivot);

    // Bow-holding arm (extended forward in +Z local space)
    const upperArmGeo = new THREE.CapsuleGeometry(0.085, 0.52, 6, 8);
    const bowArmMesh = new THREE.Mesh(upperArmGeo, this.tunicMat);
    bowArmMesh.rotation.x = Math.PI / 2;
    bowArmMesh.position.set(0.18, 0, 0.36);
    bowArmMesh.castShadow = true;
    this.bowArm.add(bowArmMesh);

    const bowHand = new THREE.Mesh(new THREE.SphereGeometry(0.075, 8, 8), this.skinMat);
    bowHand.position.set(0.18, 0, 0.68);
    this.bowArm.add(bowHand);
    this.bowPivot.add(this.bowArm);

    // Draw arm (pulls bowstring back toward cheek)
    const drawArmMesh = new THREE.Mesh(upperArmGeo, this.tunicMat);
    drawArmMesh.rotation.x = Math.PI / 2;
    drawArmMesh.position.set(-0.18, 0, 0.24);
    drawArmMesh.castShadow = true;
    this.drawArm.add(drawArmMesh);
    const drawHand = new THREE.Mesh(new THREE.SphereGeometry(0.075, 8, 8), this.skinMat);
    drawHand.position.set(-0.12, 0, 0.45);
    this.drawArm.add(drawHand);
    this.bowPivot.add(this.drawArm);

    // Curved Recurve Yew Longbow (bright ivory-yew finish like C64 white bow, realistic wood shading)
    const bowCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.18, -0.82, 0.48),
      new THREE.Vector3(0.18, -0.45, 0.72),
      new THREE.Vector3(0.18, 0.0, 0.76),
      new THREE.Vector3(0.18, 0.45, 0.72),
      new THREE.Vector3(0.18, 0.82, 0.48),
    ]);
    const bowGeo = new THREE.TubeGeometry(bowCurve, 20, 0.032, 8, false);
    const bowMesh = new THREE.Mesh(bowGeo, woodMat);
    bowMesh.castShadow = true;
    this.bowPivot.add(bowMesh);

    // Dynamic Bowstring
    const stringPts = [
      new THREE.Vector3(0.18, -0.82, 0.48),
      new THREE.Vector3(0.18, 0.0, 0.48),
      new THREE.Vector3(0.18, 0.82, 0.48),
    ];
    const stringGeo = new THREE.BufferGeometry().setFromPoints(stringPts);
    this.bowStringLine = new THREE.Line(
      stringGeo,
      new THREE.LineBasicMaterial({ color: 0xf0ead6 })
    );
    this.bowPivot.add(this.bowStringLine);

    // Nocked Arrow (visible when arrow is nocked!)
    this.nockedArrow = new THREE.Group();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 1.08, 6), woodMat);
    shaft.rotation.x = Math.PI / 2;
    this.nockedArrow.add(shaft);
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.16, 4), steelMat);
    tip.rotation.x = Math.PI / 2;
    tip.position.z = 0.58;
    this.nockedArrow.add(tip);
    const fletch1 = new THREE.Mesh(new THREE.BoxGeometry(0.01, 0.11, 0.18), featherMat);
    fletch1.position.z = -0.44;
    const fletch2 = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.01, 0.18), featherMat);
    fletch2.position.z = -0.44;
    this.nockedArrow.add(fletch1, fletch2);
    this.nockedArrow.position.set(0.18, 0, 0.56);
    this.nockedArrow.visible = false;
    this.bowPivot.add(this.nockedArrow);

    // Subtle translucent moonlight aim sight line extending from arrow tip
    const aimPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 10; i++) {
      aimPts.push(new THREE.Vector3(0.18, 0, 1.15 + i * 0.48));
    }
    const aimGeo = new THREE.BufferGeometry().setFromPoints(aimPts);
    this.aimGuideLine = new THREE.Line(
      aimGeo,
      new THREE.LineDashedMaterial({
        color: 0xdbeafe,
        dashSize: 0.22,
        gapSize: 0.22,
        transparent: true,
        opacity: 0.42,
      })
    );
    this.aimGuideLine.computeLineDistances();
    this.aimGuideLine.visible = false;
    this.bowPivot.add(this.aimGuideLine);

    // Build 4 physical ground reserve quivers flanking the archer foreground
    const qPositions = [-4.2, -2.5, 2.5, 4.2];
    for (const qx of qPositions) {
      const gq = new THREE.Group();
      const body = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.13, 0.72, 10), leatherMat);
      body.position.y = 0.36;
      body.castShadow = true;
      gq.add(body);
      for (let a = 0; a < 5; a++) {
        const ang = (a / 5) * Math.PI * 2;
        const arr = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.34, 5), woodMat);
        arr.position.set(Math.cos(ang) * 0.07, 0.82, Math.sin(ang) * 0.07);
        const f = new THREE.Mesh(new THREE.ConeGeometry(0.04, 0.12, 4), featherMat);
        f.position.y = 0.14;
        arr.add(f);
        gq.add(arr);
      }
      gq.position.set(qx, 0, 2.15);
      gq.rotation.z = qx < 0 ? 0.14 : -0.14;
      this.groundQuiversGroup.add(gq);
      this.groundQuivers.push(gq);
    }
  }

  public setReserveQuiversVisible(count: number): void {
    for (let i = 0; i < this.groundQuivers.length; i++) {
      this.groundQuivers[i].visible = i < count;
    }
  }

  public startDeath(cause: DeathCause): void {
    this.deathTimer = 0;
    this.currentDeathCause = cause;
    this.nockedArrow.visible = false;
    this.aimGuideLine.visible = false;
  }

  public resetAppearance(): void {
    this.deathTimer = 0;
    this.currentDeathCause = null;
    this.bodyGroup.position.set(0, 0, 0);
    this.bodyGroup.rotation.set(0, 0, 0);
    this.bodyGroup.scale.set(1, 1, 1);
    this.upperBody.rotation.set(0, 0, 0);
    this.tunicMat.color.setHex(0x2556a8);
    this.tunicMat.emissive.setHex(0x000000);
    this.skinMat.color.setHex(0xe6b88a);
    this.skinMat.emissive.setHex(0x000000);
    this.pantsMat.color.setHex(0x1c1e24);
    this.pantsMat.emissive.setHex(0x000000);
  }

  public getArrowSpawnWorldPosition(): THREE.Vector3 {
    const pos = new THREE.Vector3(0.18, 0, 1.05);
    this.bowPivot.localToWorld(pos);
    return pos;
  }

  public getAimDirection(): THREE.Vector3 {
    // 2D gameplay plane (X, Y) with Z = 0
    return new THREE.Vector3(
      Math.cos(this.aimElevationRad) * this.facing,
      Math.sin(this.aimElevationRad),
      0
    ).normalize();
  }

  public update(
    dt: number,
    elapsed: number,
    state: ArcherAnimState,
    facing: -1 | 1,
    aimElevationRad: number,
    isNocked: boolean,
    showAimGuide: boolean
  ): void {
    this.facing = facing;
    this.aimElevationRad = aimElevationRad;

    if (state === 'dying') {
      this.deathTimer += dt;
      this.updateDeathAnimation();
      return;
    }

    if (state === 'victory_dance') {
      // Iconic C64 Forbidden Forest celebratory bounce facing front-center with bow raised overhead!
      this.root.rotation.y += (0 - this.root.rotation.y) * Math.min(1, dt * 10);
      const bounce = Math.abs(Math.sin(elapsed * 9.5));
      this.bodyGroup.position.y = bounce * 0.42;
      this.bodyGroup.position.x = Math.sin(elapsed * 4.75) * 0.35;
      this.bodyGroup.rotation.z = Math.sin(elapsed * 4.75) * 0.12;
      this.bowPivot.rotation.x = -Math.PI * 0.48;
      this.leftLeg.rotation.x = Math.sin(elapsed * 9.5) * 0.45;
      this.rightLeg.rotation.x = -Math.sin(elapsed * 9.5) * 0.45;
      this.nockedArrow.visible = false;
      this.aimGuideLine.visible = false;
      return;
    }

    // Smoothly turn archer left (-PI/2) or right (+PI/2) in 3D space!
    const targetRotY = facing === 1 ? Math.PI / 2 : -Math.PI / 2;
    this.root.rotation.y += (targetRotY - this.root.rotation.y) * Math.min(1, dt * 14);
    this.bodyGroup.position.x = 0;
    this.bodyGroup.rotation.z = 0;

    // Smoothly pull bowstring back when nocked
    const targetDraw = isNocked && state === 'aiming' ? 1 : 0;
    this.drawAmount += (targetDraw - this.drawAmount) * Math.min(1, dt * 12);

    const pullZ = 0.48 - this.drawAmount * 0.42;
    const strAttr = this.bowStringLine.geometry.attributes.position as THREE.BufferAttribute;
    strAttr.setXYZ(1, 0.18, 0, pullZ);
    strAttr.needsUpdate = true;

    this.drawArm.position.z = -this.drawAmount * 0.32;
    this.nockedArrow.visible = isNocked && state === 'aiming';
    this.nockedArrow.position.z = 0.56 - this.drawAmount * 0.36;
    this.aimGuideLine.visible = isNocked && state === 'aiming' && showAimGuide;

    if (state === 'running') {
      this.runCycle += dt * 14;
      const stride = Math.sin(this.runCycle);
      this.leftLeg.rotation.x = stride * 0.85;
      this.rightLeg.rotation.x = -stride * 0.85;
      this.bodyGroup.position.y = Math.abs(Math.cos(this.runCycle)) * 0.16;
      this.upperBody.rotation.x = 0.22; // Athletic forward sprint lean
      this.bowPivot.rotation.x = 0.25 + stride * 0.12;
      this.capeMesh.rotation.x = 0.28 + Math.abs(stride) * 0.18;
      this.headGroup.rotation.x = -0.14;
    } else if (state === 'aiming') {
      // Planted archer stance, torso & bow track aim elevation!
      this.leftLeg.rotation.x = 0.22;
      this.rightLeg.rotation.x = -0.22;
      this.bodyGroup.position.y = Math.sin(elapsed * 2.5) * 0.02;
      this.upperBody.rotation.x = -aimElevationRad * 0.28;
      // Local +Z aims forward; rotating around -X pitches bow UP!
      this.bowPivot.rotation.x = -aimElevationRad * 0.72;
      this.headGroup.rotation.x = -aimElevationRad * 0.4;
      this.capeMesh.rotation.x = 0.05;
    } else {
      // Idle alert breathing
      this.leftLeg.rotation.x *= 0.85;
      this.rightLeg.rotation.x *= 0.85;
      this.bodyGroup.position.y = Math.sin(elapsed * 2.6) * 0.03;
      this.upperBody.rotation.x = 0.03;
      this.bowPivot.rotation.x = 0.18;
      this.headGroup.rotation.x = 0;
      this.capeMesh.rotation.x = 0.04;
    }
  }

  private updateDeathAnimation(): void {
    const t = this.deathTimer;
    if (this.currentDeathCause === 'snake') {
      // Iconic C64 Forbidden Forest golden-yellow skeletal dissolve!
      const pulse = Math.sin(t * 28) * 0.5 + 0.5;
      this.tunicMat.color.setHex(0xffe042);
      this.tunicMat.emissive.setHex(0xd4a100);
      this.tunicMat.emissiveIntensity = 0.5 + pulse * 0.9;
      this.skinMat.color.setHex(0xfff59d);
      this.skinMat.emissive.setHex(0xffc400);
      this.pantsMat.color.setHex(0xe5b822);
      this.bodyGroup.position.x = Math.sin(t * 42) * 0.12 * Math.max(0, 1 - t * 0.5);
      const melt = Math.min(1, Math.max(0, (t - 0.55) * 0.9));
      this.bodyGroup.scale.set(1 + melt * 0.35, Math.max(0.18, 1 - melt * 0.82), 1 + melt * 0.35);
      return;
    }

    if (this.currentDeathCause === 'wyrm') {
      // Incinerated in fiery orange glow
      this.tunicMat.color.setHex(0x22100a);
      this.tunicMat.emissive.setHex(0xff4500);
      this.tunicMat.emissiveIntensity = Math.max(0, 1.4 - t * 0.6);
      this.skinMat.color.setHex(0x3a1810);
      const collapse = Math.min(1, t * 1.2);
      this.bodyGroup.rotation.x = -collapse * (Math.PI / 2);
      this.bodyGroup.position.y = -collapse * 0.18;
      return;
    }

    if (this.currentDeathCause === 'out_of_arrows') {
      // Sinks to knees in defeat
      const kneel = Math.min(1, t * 1.4);
      this.bodyGroup.position.y = -kneel * 0.55;
      this.upperBody.rotation.x = kneel * 0.7;
      this.bowPivot.rotation.x = kneel * 1.1;
      return;
    }

    // Classic bloody stagger & collapse (spider / wasp / frog / phantom / demogorgon)
    if (t < 0.5) {
      this.bodyGroup.position.x = Math.sin(t * 45) * 0.1;
      this.upperBody.rotation.x = -t * 0.8;
      this.bowPivot.rotation.x = -0.8;
    } else {
      const fall = Math.min(1, (t - 0.5) * 1.8);
      this.bodyGroup.rotation.x = -fall * (Math.PI / 2);
      this.bodyGroup.position.y = -fall * 0.2;
    }
  }
}
