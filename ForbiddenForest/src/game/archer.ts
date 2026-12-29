import * as THREE from 'three';
import { ProceduralTextureSet } from './textures';
import { DeathCause } from './types';

export type ArcherAnimState = 'idle' | 'running' | 'aiming' | 'victory_dance' | 'dying';

/**
 * Helper to create sculpted anatomical lathe meshes with subtle organic fold/muscle irregularity.
 */
function createSculptedLathe(
  points: [number, number][],
  segments: number,
  foldFreq = 0,
  foldAmp = 0
): THREE.BufferGeometry {
  const pts = points.map(([r, y]) => new THREE.Vector2(r, y));
  const geo = new THREE.LatheGeometry(pts, segments);
  if (foldFreq > 0 && foldAmp > 0) {
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const ang = Math.atan2(z, x);
      const rad = Math.hypot(x, z);
      if (rad > 0.01) {
        const ripple = 1 + Math.sin(ang * foldFreq + y * 5.0) * foldAmp;
        pos.setX(i, x * ripple);
        pos.setZ(i, z * ripple);
      }
    }
    geo.computeVertexNormals();
  }
  return geo;
}

/**
 * AAA Sculpted Medieval Hooded Ranger Archer honoring Paul Norman's 1983 C64 silhouette
 * (royal forest-blue hooded tunic, white back quiver, dark trousers, ivory-yew longbow)
 * with realistic anatomical proportions, woven cloth & leather PBR normals, draped cloak,
 * sculpted face beneath overhanging cowl, leather bracers/boots, and dynamically flexing recurve bow.
 */
export class Archer3D {
  public readonly root = new THREE.Group();
  private readonly bodyGroup = new THREE.Group();
  private readonly upperBody = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly bowPivot = new THREE.Group();
  private readonly bowArm = new THREE.Group();
  private readonly drawArm = new THREE.Group();
  private readonly drawForearm = new THREE.Group();
  private readonly leftLeg = new THREE.Group();
  private readonly leftShin = new THREE.Group();
  private readonly rightLeg = new THREE.Group();
  private readonly rightShin = new THREE.Group();

  private readonly upperBowLimb: THREE.Group;
  private readonly lowerBowLimb: THREE.Group;
  private readonly bowStringLine: THREE.Line;
  private readonly nockedArrow: THREE.Group;
  private readonly aimGuideLine: THREE.Line;
  private readonly capeGroup = new THREE.Group();

  // Materials swapped during iconic snake skeletal-melt or wyrm burn deaths
  private readonly tunicMat: THREE.MeshStandardMaterial;
  private readonly cloakMat: THREE.MeshStandardMaterial;
  private readonly skinMat: THREE.MeshStandardMaterial;
  private readonly pantsMat: THREE.MeshStandardMaterial;

  // Physical 3D reserve quivers standing in the mossy foreground (4 quivers, 2 each side!)
  public readonly groundQuiversGroup = new THREE.Group();
  private readonly groundQuivers: THREE.Group[] = [];

  private drawAmount = 0;
  private runCycle = 0;
  private deathTimer = 0;
  private currentDeathCause: DeathCause | null = null;
  private facing: -1 | 1 = 1;
  private aimElevationRad = 0.2;

  constructor(textures: ProceduralTextureSet) {
    this.tunicMat = new THREE.MeshStandardMaterial({
      color: 0x2658ab,
      map: textures.clothMap,
      normalMap: textures.clothNormal,
      normalScale: new THREE.Vector2(1.1, 1.1),
      roughness: 0.82,
      metalness: 0.04,
    });
    this.cloakMat = new THREE.MeshStandardMaterial({
      color: 0x17376e,
      map: textures.clothMap,
      normalMap: textures.clothNormal,
      normalScale: new THREE.Vector2(1.3, 1.3),
      roughness: 0.88,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });
    this.skinMat = new THREE.MeshStandardMaterial({
      color: 0xe3b185,
      roughness: 0.56,
      metalness: 0.02,
    });
    this.pantsMat = new THREE.MeshStandardMaterial({
      color: 0x20242c,
      map: textures.clothMap,
      normalMap: textures.clothNormal,
      roughness: 0.86,
    });
    const leatherMat = new THREE.MeshStandardMaterial({
      color: 0x6b452a,
      map: textures.leatherMap,
      normalMap: textures.leatherNormal,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughness: 0.62,
      metalness: 0.08,
    });
    const darkLeatherMat = new THREE.MeshStandardMaterial({
      color: 0x3b2416,
      map: textures.leatherMap,
      normalMap: textures.leatherNormal,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughness: 0.55,
      metalness: 0.12,
    });
    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xd9a84c,
      roughness: 0.28,
      metalness: 0.88,
    });
    const yewWoodMat = new THREE.MeshStandardMaterial({
      color: 0xd4b27c,
      map: textures.barkMap,
      roughness: 0.48,
      metalness: 0.06,
    });
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0xe2eaf2,
      roughness: 0.2,
      metalness: 0.92,
    });
    const ivoryQuiverMat = new THREE.MeshStandardMaterial({
      color: 0xebe8df,
      map: textures.leatherMap,
      normalMap: textures.leatherNormal,
      roughness: 0.58,
    });
    const featherMat = new THREE.MeshStandardMaterial({
      color: 0xf8fafc,
      roughness: 0.5,
    });
    const crimsonFletchMat = new THREE.MeshStandardMaterial({
      color: 0xb91c1c,
      roughness: 0.55,
    });

    this.root.add(this.bodyGroup);

    // ===== 1. ARTICULATED ANATOMICAL LEGS & CUFFED MEDIEVAL RIDING BOOTS =====
    const buildLeg = (): { hip: THREE.Group; knee: THREE.Group } => {
      const hip = new THREE.Group();
      const thighGeo = createSculptedLathe(
        [
          [0.095, -0.48],
          [0.12, -0.35],
          [0.145, -0.18],
          [0.155, -0.04],
          [0.12, 0.04],
        ],
        12
      );
      const thigh = new THREE.Mesh(thighGeo, this.pantsMat);
      thigh.scale.set(0.95, 1, 1.08);
      thigh.castShadow = true;
      hip.add(thigh);

      const knee = new THREE.Group();
      knee.position.set(0, -0.48, 0);
      hip.add(knee);

      // Kneecap / leather boot cuff
      const cuffGeo = createSculptedLathe(
        [
          [0.105, -0.08],
          [0.132, 0.01],
          [0.138, 0.06],
          [0.105, 0.06],
        ],
        12
      );
      const cuff = new THREE.Mesh(cuffGeo, leatherMat);
      cuff.castShadow = true;
      knee.add(cuff);

      // Sculpted calf boot shaft
      const shinGeo = createSculptedLathe(
        [
          [0.085, -0.44],
          [0.092, -0.32],
          [0.115, -0.18],
          [0.112, -0.04],
        ],
        12
      );
      const shin = new THREE.Mesh(shinGeo, darkLeatherMat);
      shin.castShadow = true;
      knee.add(shin);

      // Contoured medieval boot foot + heel
      const footShape = new THREE.Shape();
      footShape.moveTo(-0.1, 0);
      footShape.lineTo(0.24, 0);
      footShape.quadraticCurveTo(0.32, 0.04, 0.28, 0.1);
      footShape.quadraticCurveTo(0.14, 0.16, -0.08, 0.15);
      footShape.closePath();
      const footGeo = new THREE.ExtrudeGeometry(footShape, {
        depth: 0.17,
        bevelEnabled: true,
        bevelThickness: 0.025,
        bevelSize: 0.02,
        bevelSegments: 3,
      });
      footGeo.center();
      const boot = new THREE.Mesh(footGeo, darkLeatherMat);
      boot.rotation.y = -Math.PI / 2;
      boot.position.set(0, -0.48, 0.08);
      boot.castShadow = true;
      knee.add(boot);

      return { hip, knee };
    };

    const lLeg = buildLeg();
    this.leftLeg = lLeg.hip;
    this.leftShin = lLeg.knee;
    this.leftLeg.position.set(-0.155, 1.0, 0);
    this.bodyGroup.add(this.leftLeg);

    const rLeg = buildLeg();
    this.rightLeg = rLeg.hip;
    this.rightShin = rLeg.knee;
    this.rightLeg.position.set(0.155, 1.0, 0);
    this.bodyGroup.add(this.rightLeg);

    // ===== 2. SCULPTED ANATOMICAL TORSO, PLEATED TUNIC, BALDRIC & FLOWING CLOAK =====
    this.upperBody.position.set(0, 1.02, 0);
    this.bodyGroup.add(this.upperBody);

    // Anatomical V-tapered ranger chest/waist
    const torsoGeo = createSculptedLathe(
      [
        [0.22, 0.0],
        [0.205, 0.14], // cinched waist
        [0.245, 0.34],
        [0.295, 0.58], // broad chest
        [0.31, 0.72], // shoulders
        [0.16, 0.82], // collar
      ],
      16,
      6,
      0.035
    );
    const torso = new THREE.Mesh(torsoGeo, this.tunicMat);
    torso.scale.set(1.06, 1, 0.78);
    torso.castShadow = true;
    this.upperBody.add(torso);

    // Layered pleated medieval ranger tunic skirt with cloth folds!
    const skirtGeo = createSculptedLathe(
      [
        [0.37, -0.34],
        [0.32, -0.16],
        [0.25, 0.02],
        [0.215, 0.13],
      ],
      18,
      9,
      0.075
    );
    const tunicSkirt = new THREE.Mesh(skirtGeo, this.tunicMat);
    tunicSkirt.scale.set(1.05, 1, 0.86);
    tunicSkirt.castShadow = true;
    this.upperBody.add(tunicSkirt);

    // Cinched leather waist belt + brass buckle + side utility pouch
    const beltGeo = createSculptedLathe(
      [
        [0.235, 0.07],
        [0.242, 0.12],
        [0.235, 0.17],
      ],
      16
    );
    const belt = new THREE.Mesh(beltGeo, darkLeatherMat);
    belt.scale.set(1.06, 1, 0.82);
    this.upperBody.add(belt);

    const buckle = new THREE.Mesh(new THREE.TorusGeometry(0.055, 0.015, 6, 10), brassMat);
    buckle.position.set(0, 0.12, 0.21);
    this.upperBody.add(buckle);

    const pouch = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.14, 0.09), leatherMat);
    pouch.position.set(0.24, 0.05, 0.06);
    pouch.rotation.z = -0.15;
    this.upperBody.add(pouch);

    // Diagonal cross-chest leather baldric harness
    const baldric = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.032, 6, 18), darkLeatherMat);
    baldric.position.set(0, 0.44, 0);
    baldric.rotation.set(0.25, 0.1, 0.88);
    baldric.scale.set(1.05, 1.35, 0.72);
    this.upperBody.add(baldric);

    // Sculpted layered leather shoulder pauldrons & ranger shoulder mantle
    const mantleGeo = createSculptedLathe(
      [
        [0.42, 0.5],
        [0.37, 0.66],
        [0.24, 0.8],
        [0.14, 0.84],
      ],
      16,
      7,
      0.06
    );
    const mantle = new THREE.Mesh(mantleGeo, this.cloakMat);
    mantle.scale.set(1.12, 1, 0.85);
    mantle.castShadow = true;
    this.upperBody.add(mantle);

    // Flowing articulated back cloak panel (billows when running!)
    const cloakGeo = new THREE.PlaneGeometry(0.68, 1.15, 6, 8);
    const cPos = cloakGeo.attributes.position;
    for (let i = 0; i < cPos.count; i++) {
      const x = cPos.getX(i);
      const y = cPos.getY(i);
      const t = (0.575 - y) / 1.15; // 0 top -> 1 bottom hem
      const spread = 1 + t * 0.42;
      const drapeZ = -0.18 - t * 0.22 + Math.sin(x * 11) * 0.045 * t;
      cPos.setXYZ(i, x * spread, y - 0.575, drapeZ);
    }
    cloakGeo.computeVertexNormals();
    const cloakMesh = new THREE.Mesh(cloakGeo, this.cloakMat);
    cloakMesh.castShadow = true;
    this.capeGroup.position.set(0, 0.76, -0.05);
    this.capeGroup.add(cloakMesh);
    this.upperBody.add(this.capeGroup);

    // Detailed White-Leather Back Quiver with brass rim & 7 feathered arrows
    const quiverGroup = new THREE.Group();
    const quiverGeo = createSculptedLathe(
      [
        [0.062, -0.34],
        [0.075, -0.1],
        [0.095, 0.28],
        [0.105, 0.34],
      ],
      12
    );
    const quiverTube = new THREE.Mesh(quiverGeo, ivoryQuiverMat);
    quiverTube.castShadow = true;
    quiverGroup.add(quiverTube);
    const qBand1 = new THREE.Mesh(new THREE.TorusGeometry(0.096, 0.014, 6, 12), brassMat);
    qBand1.rotation.x = Math.PI / 2;
    qBand1.position.y = 0.28;
    const qBand2 = new THREE.Mesh(new THREE.TorusGeometry(0.078, 0.013, 6, 12), leatherMat);
    qBand2.rotation.x = Math.PI / 2;
    qBand2.position.y = -0.08;
    quiverGroup.add(qBand1, qBand2);

    for (let i = 0; i < 7; i++) {
      const ang = (i / 7) * Math.PI * 2;
      const rad = i === 0 ? 0 : 0.042;
      const arr = new THREE.Group();
      const s = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.22, 5), yewWoodMat);
      s.position.y = 0.4;
      const f = new THREE.Mesh(new THREE.ConeGeometry(0.028, 0.13, 4), i % 3 === 0 ? crimsonFletchMat : featherMat);
      f.position.y = 0.48;
      arr.add(s, f);
      arr.position.set(Math.cos(ang) * rad, 0, Math.sin(ang) * rad);
      arr.rotation.z = (i - 3) * 0.04;
      quiverGroup.add(arr);
    }
    quiverGroup.position.set(-0.08, 0.56, -0.27);
    quiverGroup.rotation.z = -0.34;
    quiverGroup.rotation.x = 0.16;
    this.upperBody.add(quiverGroup);

    // ===== 3. SCULPTED HEAD, FACE & OVERHANGING MEDIEVAL RANGER COWL =====
    this.headGroup.position.set(0, 0.9, 0.02);
    this.upperBody.add(this.headGroup);

    // Neck + scarf collar
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.078, 0.09, 0.16, 10), this.skinMat);
    neck.position.y = -0.05;
    this.headGroup.add(neck);

    // Sculpted anatomical cranium & jaw
    const skullGeo = createSculptedLathe(
      [
        [0.01, -0.11],
        [0.085, -0.08], // chin/jaw
        [0.145, -0.01], // cheeks
        [0.162, 0.08], // brow
        [0.15, 0.18], // crown
        [0.01, 0.22],
      ],
      14
    );
    const headMesh = new THREE.Mesh(skullGeo, this.skinMat);
    headMesh.scale.set(0.92, 1.0, 1.08);
    headMesh.position.y = 0.05;
    headMesh.castShadow = true;
    this.headGroup.add(headMesh);

    // Sculpted nose bridge & brow ridge
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.028, 0.075, 5), this.skinMat);
    nose.position.set(0, 0.07, 0.175);
    nose.rotation.x = Math.PI * 0.42;
    this.headGroup.add(nose);

    // Intense lit eyes peering beneath the cowl
    const eyeWhiteMat = new THREE.MeshStandardMaterial({ color: 0xf4f4f8, roughness: 0.2 });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x162436 });
    for (const s of [-1, 1]) {
      const ew = new THREE.Mesh(new THREE.SphereGeometry(0.023, 8, 8), eyeWhiteMat);
      ew.position.set(s * 0.052, 0.095, 0.152);
      const ep = new THREE.Mesh(new THREE.SphereGeometry(0.013, 6, 6), pupilMat);
      ep.position.set(s * 0.052, 0.095, 0.168);
      this.headGroup.add(ew, ep);
    }

    // Deep draped overhanging pointed medieval ranger hood!
    const hoodGeo = createSculptedLathe(
      [
        [0.24, -0.08],
        [0.22, 0.04],
        [0.215, 0.17],
        [0.175, 0.26],
        [0.04, 0.34],
      ],
      16,
      5,
      0.04
    );
    const hoodShell = new THREE.Mesh(hoodGeo, this.tunicMat);
    hoodShell.scale.set(0.98, 1.0, 1.24);
    hoodShell.position.set(0, 0.03, -0.04);
    hoodShell.rotation.x = 0.22; // tilts overhanging brow visor forward!
    hoodShell.castShadow = true;
    this.headGroup.add(hoodShell);

    // Pointed draped hood tail flowing behind head
    const tailCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0.24, -0.14),
      new THREE.Vector3(0, 0.17, -0.32),
      new THREE.Vector3(0, 0.04, -0.44),
    ]);
    const hoodTail = new THREE.Mesh(
      new THREE.TubeGeometry(tailCurve, 8, 0.085, 8, false),
      this.cloakMat
    );
    hoodTail.scale.set(1.0, 0.85, 1.0);
    this.headGroup.add(hoodTail);

    // ===== 4. ARTICULATED BOW ARM, LEATHER BRACER, DRAW ARM & FLEXING RECURVE LONGBOW =====
    this.bowPivot.position.set(0, 0.68, 0.06);
    this.upperBody.add(this.bowPivot);

    // Bow-holding arm (shoulder -> sleeve -> leather vambrace -> gloved hand)
    const buildArmSegment = (len: number, rTop: number, rBot: number, mat: THREE.Material): THREE.Mesh => {
      const g = createSculptedLathe(
        [
          [rBot, 0],
          [rBot * 1.06, len * 0.35],
          [rTop * 1.04, len * 0.72],
          [rTop, len],
        ],
        10
      );
      g.rotateX(Math.PI / 2);
      const m = new THREE.Mesh(g, mat);
      m.castShadow = true;
      return m;
    };

    const bowUpper = buildArmSegment(0.32, 0.092, 0.074, this.tunicMat);
    bowUpper.position.set(0.24, 0, 0.04);
    const bowBracer = buildArmSegment(0.32, 0.076, 0.058, leatherMat);
    bowBracer.position.set(0.21, 0, 0.36);
    const bowGlove = new THREE.Mesh(new THREE.SphereGeometry(0.066, 10, 10), darkLeatherMat);
    bowGlove.scale.set(0.9, 0.85, 1.25);
    bowGlove.position.set(0.19, 0, 0.7);
    this.bowArm.add(bowUpper, bowBracer, bowGlove);
    this.bowPivot.add(this.bowArm);

    // Draw arm (shoulder -> elbow -> drawing hand pulling bowstring!)
    const drawUpper = buildArmSegment(0.3, 0.092, 0.074, this.tunicMat);
    drawUpper.position.set(-0.24, 0, 0.04);
    drawUpper.rotation.y = 0.25;
    this.drawArm.add(drawUpper);

    this.drawForearm.position.set(-0.16, 0, 0.32);
    const drawBracer = buildArmSegment(0.28, 0.074, 0.056, leatherMat);
    drawBracer.rotation.y = 0.52;
    const drawGlove = new THREE.Mesh(new THREE.SphereGeometry(0.064, 10, 10), darkLeatherMat);
    drawGlove.position.set(0.16, 0, 0.26);
    this.drawForearm.add(drawBracer, drawGlove);
    this.drawArm.add(this.drawForearm);
    this.bowPivot.add(this.drawArm);

    // Masterwork Laminated Recurve Yew Longbow with leather grip & dynamically flexing upper/lower limbs!
    const bowRiser = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.24, 8), darkLeatherMat);
    bowRiser.position.set(0.19, 0, 0.75);
    this.bowPivot.add(bowRiser);

    const buildLimb = (sign: 1 | -1): THREE.Group => {
      const grp = new THREE.Group();
      grp.position.set(0.19, sign * 0.11, 0.75);
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, sign * 0.34, -0.04),
        new THREE.Vector3(0, sign * 0.64, -0.18),
        new THREE.Vector3(0, sign * 0.79, -0.27),
      ]);
      const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 14, 0.026, 8, false), yewWoodMat);
      mesh.castShadow = true;
      grp.add(mesh);
      // Carved horn nock tip
      const hornTip = new THREE.Mesh(new THREE.ConeGeometry(0.025, 0.08, 6), ivoryQuiverMat);
      hornTip.position.set(0, sign * 0.81, -0.28);
      hornTip.rotation.x = sign * -0.5;
      grp.add(hornTip);
      return grp;
    };

    this.upperBowLimb = buildLimb(1);
    this.lowerBowLimb = buildLimb(-1);
    this.bowPivot.add(this.upperBowLimb, this.lowerBowLimb);

    // Dynamic Bowstring
    const stringPts = [
      new THREE.Vector3(0.19, -0.9, 0.48),
      new THREE.Vector3(0.19, 0.0, 0.48),
      new THREE.Vector3(0.19, 0.9, 0.48),
    ];
    this.bowStringLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(stringPts),
      new THREE.LineBasicMaterial({ color: 0xf5efe0 })
    );
    this.bowPivot.add(this.bowStringLine);

    // Nocked Broadhead Arrow
    this.nockedArrow = new THREE.Group();
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 1.15, 6), yewWoodMat);
    shaft.rotation.x = Math.PI / 2;
    this.nockedArrow.add(shaft);
    const broadhead = new THREE.Mesh(new THREE.ConeGeometry(0.044, 0.18, 4), steelMat);
    broadhead.rotation.x = Math.PI / 2;
    broadhead.position.z = 0.62;
    this.nockedArrow.add(broadhead);
    for (let f = 0; f < 3; f++) {
      const vane = new THREE.Mesh(
        new THREE.BoxGeometry(0.008, 0.09, 0.2),
        f === 0 ? crimsonFletchMat : featherMat
      );
      vane.position.z = -0.46;
      vane.rotation.z = (f / 3) * Math.PI * 2;
      this.nockedArrow.add(vane);
    }
    this.nockedArrow.position.set(0.19, 0, 0.56);
    this.nockedArrow.visible = false;
    this.bowPivot.add(this.nockedArrow);

    // Subtle moonlight aim trajectory guide
    const aimPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 10; i++) {
      aimPts.push(new THREE.Vector3(0.19, 0, 1.2 + i * 0.48));
    }
    this.aimGuideLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(aimPts),
      new THREE.LineDashedMaterial({
        color: 0xe0f2fe,
        dashSize: 0.22,
        gapSize: 0.22,
        transparent: true,
        opacity: 0.44,
      })
    );
    this.aimGuideLine.computeLineDistances();
    this.aimGuideLine.visible = false;
    this.bowPivot.add(this.aimGuideLine);

    // ===== 5. DETAILED 3D LEATHER GROUND RESERVE QUIVERS (4 FLANKING ARCHER) =====
    const qPositions = [-4.2, -2.5, 2.5, 4.2];
    for (const qx of qPositions) {
      const gq = new THREE.Group();
      const bodyGeo = createSculptedLathe(
        [
          [0.11, 0],
          [0.135, 0.24],
          [0.16, 0.62],
          [0.175, 0.72],
        ],
        12
      );
      const body = new THREE.Mesh(bodyGeo, leatherMat);
      body.castShadow = true;
      gq.add(body);
      const topRim = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.022, 6, 14), brassMat);
      topRim.rotation.x = Math.PI / 2;
      topRim.position.y = 0.71;
      const midStrap = new THREE.Mesh(new THREE.TorusGeometry(0.142, 0.018, 6, 14), darkLeatherMat);
      midStrap.rotation.x = Math.PI / 2;
      midStrap.position.y = 0.34;
      gq.add(topRim, midStrap);

      for (let a = 0; a < 7; a++) {
        const ang = (a / 7) * Math.PI * 2;
        const rad = a === 0 ? 0 : 0.078;
        const arr = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 0.38, 5), yewWoodMat);
        arr.position.set(Math.cos(ang) * rad, 0.84, Math.sin(ang) * rad);
        arr.rotation.z = (a % 3 - 1) * 0.07;
        const f = new THREE.Mesh(
          new THREE.ConeGeometry(0.036, 0.13, 4),
          a % 3 === 0 ? crimsonFletchMat : featherMat
        );
        f.position.y = 0.16;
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
    this.tunicMat.color.setHex(0x2658ab);
    this.tunicMat.emissive.setHex(0x000000);
    this.cloakMat.color.setHex(0x17376e);
    this.cloakMat.emissive.setHex(0x000000);
    this.skinMat.color.setHex(0xe3b185);
    this.skinMat.emissive.setHex(0x000000);
    this.pantsMat.color.setHex(0x20242c);
    this.pantsMat.emissive.setHex(0x000000);
  }

  public getArrowSpawnWorldPosition(): THREE.Vector3 {
    const pos = new THREE.Vector3(0.19, 0, 1.12);
    this.bowPivot.localToWorld(pos);
    return pos;
  }

  public getAimDirection(): THREE.Vector3 {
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
      this.root.rotation.y += (0 - this.root.rotation.y) * Math.min(1, dt * 10);
      const bounce = Math.abs(Math.sin(elapsed * 9.5));
      this.bodyGroup.position.y = bounce * 0.42;
      this.bodyGroup.position.x = Math.sin(elapsed * 4.75) * 0.35;
      this.bodyGroup.rotation.z = Math.sin(elapsed * 4.75) * 0.12;
      this.bowPivot.rotation.x = -Math.PI * 0.48;
      this.leftLeg.rotation.x = Math.sin(elapsed * 9.5) * 0.45;
      this.rightLeg.rotation.x = -Math.sin(elapsed * 9.5) * 0.45;
      this.leftShin.rotation.x = Math.max(0, -this.leftLeg.rotation.x * 0.7);
      this.rightShin.rotation.x = Math.max(0, -this.rightLeg.rotation.x * 0.7);
      this.capeGroup.rotation.x = 0.25 + bounce * 0.3;
      this.nockedArrow.visible = false;
      this.aimGuideLine.visible = false;
      return;
    }

    const targetRotY = facing === 1 ? Math.PI / 2 : -Math.PI / 2;
    this.root.rotation.y += (targetRotY - this.root.rotation.y) * Math.min(1, dt * 14);
    this.bodyGroup.position.x = 0;
    this.bodyGroup.rotation.z = 0;

    // Physically bend recurve bow limbs & draw taut bowstring!
    const targetDraw = isNocked && state === 'aiming' ? 1 : 0;
    this.drawAmount += (targetDraw - this.drawAmount) * Math.min(1, dt * 12);

    this.upperBowLimb.rotation.x = -this.drawAmount * 0.24;
    this.lowerBowLimb.rotation.x = this.drawAmount * 0.24;

    const tipZ = 0.48 - this.drawAmount * 0.15;
    const pullZ = 0.48 - this.drawAmount * 0.44;
    const strAttr = this.bowStringLine.geometry.attributes.position as THREE.BufferAttribute;
    strAttr.setXYZ(0, 0.19, -0.89 + this.drawAmount * 0.04, tipZ);
    strAttr.setXYZ(1, 0.19, 0, pullZ);
    strAttr.setXYZ(2, 0.19, 0.89 - this.drawAmount * 0.04, tipZ);
    strAttr.needsUpdate = true;

    this.drawArm.position.z = -this.drawAmount * 0.36;
    this.drawForearm.rotation.y = this.drawAmount * 0.35;
    this.nockedArrow.visible = isNocked && state === 'aiming';
    this.nockedArrow.position.z = 0.56 - this.drawAmount * 0.38;
    this.aimGuideLine.visible = isNocked && state === 'aiming' && showAimGuide;

    if (state === 'running') {
      this.runCycle += dt * 14;
      const stride = Math.sin(this.runCycle);
      this.leftLeg.rotation.x = stride * 0.85;
      this.rightLeg.rotation.x = -stride * 0.85;
      this.leftShin.rotation.x = Math.max(0.05, -stride * 0.95);
      this.rightShin.rotation.x = Math.max(0.05, stride * 0.95);
      this.bodyGroup.position.y = Math.abs(Math.cos(this.runCycle)) * 0.15;
      this.upperBody.rotation.x = 0.24;
      this.upperBody.rotation.y = stride * 0.12;
      this.bowPivot.rotation.x = 0.26 + stride * 0.12;
      this.capeGroup.rotation.x = 0.45 + Math.abs(stride) * 0.28 + Math.sin(elapsed * 16) * 0.08;
      this.headGroup.rotation.x = -0.15;
    } else if (state === 'aiming') {
      this.leftLeg.rotation.x = 0.24;
      this.rightLeg.rotation.x = -0.24;
      this.leftShin.rotation.x = 0.06;
      this.rightShin.rotation.x = 0.26;
      this.bodyGroup.position.y = Math.sin(elapsed * 2.5) * 0.02;
      this.upperBody.rotation.x = -aimElevationRad * 0.26;
      this.upperBody.rotation.y = -0.22; // Classic archer side-shoulder draw stance!
      this.bowPivot.rotation.x = -aimElevationRad * 0.74;
      this.headGroup.rotation.x = -aimElevationRad * 0.38;
      this.capeGroup.rotation.x = 0.08 + Math.sin(elapsed * 2.2) * 0.04;
    } else {
      this.leftLeg.rotation.x *= 0.85;
      this.rightLeg.rotation.x *= 0.85;
      this.leftShin.rotation.x *= 0.85;
      this.rightShin.rotation.x *= 0.85;
      this.bodyGroup.position.y = Math.sin(elapsed * 2.6) * 0.025;
      this.upperBody.rotation.x = 0.03;
      this.upperBody.rotation.y *= 0.85;
      this.bowPivot.rotation.x = 0.18;
      this.headGroup.rotation.x = 0;
      this.capeGroup.rotation.x = 0.06 + Math.sin(elapsed * 1.9) * 0.045;
    }
  }

  private updateDeathAnimation(): void {
    const t = this.deathTimer;
    if (this.currentDeathCause === 'snake') {
      const pulse = Math.sin(t * 28) * 0.5 + 0.5;
      this.tunicMat.color.setHex(0xffe042);
      this.tunicMat.emissive.setHex(0xd4a100);
      this.tunicMat.emissiveIntensity = 0.5 + pulse * 0.9;
      this.cloakMat.color.setHex(0xfacc15);
      this.cloakMat.emissive.setHex(0xca8a04);
      this.skinMat.color.setHex(0xfff59d);
      this.skinMat.emissive.setHex(0xffc400);
      this.pantsMat.color.setHex(0xe5b822);
      this.bodyGroup.position.x = Math.sin(t * 42) * 0.12 * Math.max(0, 1 - t * 0.5);
      const melt = Math.min(1, Math.max(0, (t - 0.55) * 0.9));
      this.bodyGroup.scale.set(1 + melt * 0.35, Math.max(0.18, 1 - melt * 0.82), 1 + melt * 0.35);
      return;
    }

    if (this.currentDeathCause === 'wyrm') {
      this.tunicMat.color.setHex(0x22100a);
      this.tunicMat.emissive.setHex(0xff4500);
      this.tunicMat.emissiveIntensity = Math.max(0, 1.5 - t * 0.6);
      this.cloakMat.emissive.setHex(0xff3300);
      this.skinMat.color.setHex(0x3a1810);
      const collapse = Math.min(1, t * 1.2);
      this.bodyGroup.rotation.x = -collapse * (Math.PI / 2);
      this.bodyGroup.position.y = -collapse * 0.18;
      return;
    }

    if (this.currentDeathCause === 'out_of_arrows') {
      const kneel = Math.min(1, t * 1.4);
      this.bodyGroup.position.y = -kneel * 0.55;
      this.upperBody.rotation.x = kneel * 0.7;
      this.bowPivot.rotation.x = kneel * 1.1;
      return;
    }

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
