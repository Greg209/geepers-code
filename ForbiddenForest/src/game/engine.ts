import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { Archer3D, ArcherAnimState } from './archer';
import { ForestAudioEngine } from './audio';
import {
  DIFFICULTIES,
  GRAVITY,
  HISCORE_STORAGE_KEY,
  STAGE_SCORES,
  STAGES,
} from './config';
import { ForestWorld } from './forestWorld';
import {
  ArrowProjectile,
  BurstParticle,
  EnemyProjectile,
  MonsterEntity,
  MonsterFactory,
  MonsterKind,
} from './monsters';
import { createProceduralTextures, ProceduralTextureSet } from './textures';
import {
  AimMode,
  DeathCause,
  DifficultyId,
  GamePhase,
  GraphicsQuality,
  HudSnapshot,
} from './types';

interface InputState {
  left: boolean;
  right: boolean;
  up: boolean;
  down: boolean;
  shift: boolean;
  dirHoldTime: number;
}

export class ForbiddenForestEngine {
  private readonly container: HTMLElement;
  private readonly onHudUpdate: (hud: HudSnapshot) => void;

  private renderer!: THREE.WebGLRenderer;
  private composer: EffectComposer | null = null;
  private bloomPass: UnrealBloomPass | null = null;
  private envRT: THREE.WebGLRenderTarget | null = null;
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private textures!: ProceduralTextureSet;
  private world!: ForestWorld;
  private archer!: Archer3D;
  private factory!: MonsterFactory;
  private audio = new ForestAudioEngine();

  private rafId = 0;
  private lastTimestamp = 0;
  private elapsed = 0;
  private hudEmitTimer = 0;

  // Game state
  private phase: GamePhase = 'difficulty_select';
  private difficulty: DifficultyId = 'trooper';
  private stageIndex = 0;
  private score = 0;
  private hiScore = 0;
  private arrowsTotal = 50;
  private lives = 3;
  private killsCurrent = 0;
  private stageBonus = 0;
  private deathCause: DeathCause | null = null;
  private lastEventText: string | null = null;
  private eventTextTimer = 0;

  // Archer gameplay state
  private worldX = 0;
  private facing: -1 | 1 = 1;
  private aimElevationRad = 0.08; // Radians: -0.15 (ground) .. Math.PI/2 (straight up)
  private isNocked = false;
  private isRunning = false;
  private footstepTimer = 0;

  // Timers & transitions
  private phaseTimer = 0;
  private spawnTimer = 1.6;
  private lightningTimer = 1.8;
  private fireworkTimer = 0;
  private cameraShake = 0;
  private invulnTimer = 0;

  // Settings
  private isPaused = false;
  private aimMode: AimMode = 'authentic';
  private quality: GraphicsQuality = 'high';

  // Active entities
  private monsters: MonsterEntity[] = [];
  private arrows: ArrowProjectile[] = [];
  private enemyProjectiles: EnemyProjectile[] = [];
  private bursts: BurstParticle[] = [];
  private demogorgonRef: MonsterEntity | null = null;

  // Input state
  private input: InputState = {
    left: false,
    right: false,
    up: false,
    down: false,
    shift: false,
    dirHoldTime: 0,
  };

  private resizeObserver: ResizeObserver | null = null;

  constructor(container: HTMLElement, onHudUpdate: (hud: HudSnapshot) => void) {
    this.container = container;
    this.onHudUpdate = onHudUpdate;
    this.hiScore = this.loadHiScore();

    this.initScene();
    this.bindEvents();
    this.emitHud();

    this.lastTimestamp = performance.now();
    this.rafId = requestAnimationFrame(this.loop);
  }

  private loadHiScore(): number {
    try {
      const raw = window.localStorage.getItem(HISCORE_STORAGE_KEY);
      const parsed = raw ? parseInt(raw, 10) : 0;
      return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
    } catch {
      return 0;
    }
  }

  private saveHiScore(val: number): void {
    try {
      window.localStorage.setItem(HISCORE_STORAGE_KEY, String(val));
    } catch {
      // Ignore storage quota / private mode
    }
  }

  private initScene(): void {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, this.quality === 'high' ? 2 : 1.25));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.container.innerHTML = '';
    this.container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.2, 220);
    this.camera.position.set(0, 3.5, 16.4);
    this.camera.lookAt(0, 3.05, 0);

    // Procedural HDR Nocturnal Forest IBL Environment Map for realistic PBR specular reflections
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envScene = new THREE.Scene();
    const envSky = new THREE.Mesh(
      new THREE.SphereGeometry(20, 16, 12),
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        vertexShader: `
          varying vec3 vPos;
          void main() {
            vPos = position;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          varying vec3 vPos;
          void main() {
            float y = normalize(vPos).y;
            vec3 ground = vec3(0.06, 0.11, 0.06);
            vec3 horizon = vec3(0.24, 0.34, 0.48);
            vec3 zenith = vec3(0.45, 0.62, 0.92);
            vec3 col = y < 0.0 ? mix(horizon, ground, -y) : mix(horizon, zenith, pow(y, 0.7));
            gl_FragColor = vec4(col, 1.0);
          }
        `,
      })
    );
    envScene.add(envSky);
    this.envRT = pmrem.fromScene(envScene, 0.04);
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.65;
    pmrem.dispose();

    this.textures = createProceduralTextures();
    this.world = new ForestWorld(this.scene, this.textures, this.quality === 'high');
    this.factory = new MonsterFactory(this.textures);

    this.archer = new Archer3D(this.textures);
    this.archer.root.position.set(0, 0, 0);
    this.scene.add(this.archer.root);
    this.scene.add(this.archer.groundQuiversGroup);
    this.archer.setReserveQuiversVisible(4);

    // Cinematic selective UnrealBloom post-processing pipeline
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.38, 0.55, 0.78);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());
  }

  private bindEvents(): void {
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);
    window.addEventListener('resize', this.handleResize);
  }

  private handleResize = (): void => {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.composer?.setSize(width, height);
  };

  private handleKeyDown = (e: KeyboardEvent): void => {
    this.audio.unlock();

    if (this.phase === 'difficulty_select') {
      if (e.code === 'F1' || e.code === 'Digit1') {
        e.preventDefault();
        this.startNewGame('innocent');
      } else if (e.code === 'F3' || e.code === 'Digit2') {
        e.preventDefault();
        this.startNewGame('trooper');
      } else if (e.code === 'F5' || e.code === 'Digit3') {
        e.preventDefault();
        this.startNewGame('daredevil');
      } else if (e.code === 'F7' || e.code === 'Digit4') {
        e.preventDefault();
        this.startNewGame('crazy');
      }
      return;
    }

    if (e.code === 'KeyP' || e.code === 'Escape') {
      if (this.phase === 'playing') {
        e.preventDefault();
        this.togglePause();
      }
      return;
    }

    if (e.code === 'KeyM') {
      this.toggleMute();
      return;
    }

    if (this.phase === 'title_intro' && (e.code === 'Space' || e.code === 'Enter')) {
      e.preventDefault();
      this.beginStage(0);
      return;
    }

    if ((this.phase === 'game_over' || this.phase === 'victory') && (e.code === 'Space' || e.code === 'Enter')) {
      e.preventDefault();
      this.returnToDifficultySelect();
      return;
    }

    if (this.isPaused || this.phase !== 'playing') return;

    if (e.code === 'ArrowLeft' || e.code === 'KeyA') {
      e.preventDefault();
      if (!this.input.left) {
        this.input.dirHoldTime = 0;
        if (this.isNocked && this.facing === 1) {
          this.facing = -1;
        }
      }
      this.input.left = true;
    } else if (e.code === 'ArrowRight' || e.code === 'KeyD') {
      e.preventDefault();
      if (!this.input.right) {
        this.input.dirHoldTime = 0;
        if (this.isNocked && this.facing === -1) {
          this.facing = 1;
        }
      }
      this.input.right = true;
    } else if (e.code === 'ArrowUp' || e.code === 'KeyW') {
      e.preventDefault();
      this.input.up = true;
    } else if (e.code === 'ArrowDown' || e.code === 'KeyS') {
      e.preventDefault();
      this.input.down = true;
    } else if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') {
      this.input.shift = true;
      this.isNocked = false;
    } else if (e.code === 'Space' || e.code === 'KeyZ' || e.code === 'Enter') {
      e.preventDefault();
      if (!e.repeat) {
        this.triggerFireAction();
      }
    }
  };

  private handleKeyUp = (e: KeyboardEvent): void => {
    if (e.code === 'ArrowLeft' || e.code === 'KeyA') {
      this.input.left = false;
      this.input.dirHoldTime = 0;
    } else if (e.code === 'ArrowRight' || e.code === 'KeyD') {
      this.input.right = false;
      this.input.dirHoldTime = 0;
    } else if (e.code === 'ArrowUp' || e.code === 'KeyW') {
      this.input.up = false;
    } else if (e.code === 'ArrowDown' || e.code === 'KeyS') {
      this.input.down = false;
    } else if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') {
      this.input.shift = false;
    }
  };

  // Public API for React UI & Touch / Pointer Controls
  public setVirtualInput(key: 'left' | 'right' | 'up' | 'down', active: boolean): void {
    this.audio.unlock();
    if (active && (key === 'left' || key === 'right')) {
      this.input.dirHoldTime = 0;
      if (this.isNocked) {
        this.facing = key === 'left' ? -1 : 1;
      }
    }
    this.input[key] = active;
  }

  public triggerCanvasClick(clientX: number, clientY: number): void {
    this.audio.unlock();
    if (this.phase === 'title_intro') {
      this.beginStage(0);
      return;
    }
    if (this.phase !== 'playing' || this.isPaused) return;

    if (this.aimMode === 'modern') {
      // Aim directly toward clicked screen point in 3D plane!
      const rect = this.renderer.domElement.getBoundingClientRect();
      const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = -(((clientY - rect.top) / rect.height) * 2 - 1);
      const raycaster = new THREE.Raycaster();
      raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), this.camera);
      const planeZ0 = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
      const hitPoint = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(planeZ0, hitPoint)) {
        const dx = hitPoint.x;
        const dy = hitPoint.y - 1.68;
        this.facing = dx >= 0 ? 1 : -1;
        const rawAngle = Math.atan2(dy, Math.max(0.25, Math.abs(dx)));
        this.aimElevationRad = Math.max(-0.12, Math.min(Math.PI * 0.48, rawAngle));
        this.isRunning = false;
        this.isNocked = true;
        this.fireArrow();
      }
    } else {
      this.triggerFireAction();
    }
  }

  public triggerFireAction(): void {
    this.audio.unlock();
    if (this.phase !== 'playing' || this.isPaused) return;

    if (this.arrowsTotal <= 0) {
      this.triggerDeath('out_of_arrows');
      return;
    }

    if (this.aimMode === 'modern') {
      this.isRunning = false;
      this.isNocked = true;
      this.fireArrow();
      return;
    }

    // Authentic 1983 C64 Forbidden Forest control:
    // Fire toggles NOCK (roots archer in place) -> FIRE!
    if (!this.isNocked) {
      this.isNocked = true;
      this.isRunning = false;
      this.audio.playNock();
      this.emitHud();
    } else {
      this.fireArrow();
    }
  }

  public startNewGame(diff: DifficultyId): void {
    this.audio.unlock();
    this.difficulty = diff;
    const cfg = DIFFICULTIES[diff];
    this.score = 0;
    this.lives = 3;
    this.arrowsTotal = cfg.startingArrows;
    this.stageIndex = 0;
    this.killsCurrent = 0;
    this.worldX = 0;
    this.facing = 1;
    this.aimElevationRad = 0.08;
    this.isNocked = false;
    this.isRunning = false;
    this.isPaused = false;
    this.deathCause = null;
    this.lastEventText = null;

    this.clearEntities();
    this.world.clearBloodDecals();
    this.world.setVictorySky(false);
    this.archer.resetAppearance();
    this.updateGroundQuiverVisuals();

    this.phase = 'title_intro';
    this.phaseTimer = 3.2;
    this.audio.setMusicMode('playing', 0);
    this.emitHud();
  }

  public returnToDifficultySelect(): void {
    this.clearEntities();
    this.world.setVictorySky(false);
    this.archer.resetAppearance();
    this.phase = 'difficulty_select';
    this.isPaused = false;
    this.audio.setMusicMode('idle', 0);
    this.emitHud();
  }

  public togglePause(): void {
    if (this.phase !== 'playing') return;
    this.isPaused = !this.isPaused;
    this.emitHud();
  }

  public toggleMute(): void {
    this.audio.unlock();
    this.audio.setMuted(!this.audio.isMuted());
    this.emitHud();
  }

  public setAimMode(mode: AimMode): void {
    this.aimMode = mode;
    this.emitHud();
  }

  public setQuality(q: GraphicsQuality): void {
    this.quality = q;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, q === 'high' ? 2 : 1.25));
    if (this.bloomPass) {
      this.bloomPass.enabled = q === 'high';
    }
    this.emitHud();
  }

  private beginStage(idx: number): void {
    this.stageIndex = idx;
    this.killsCurrent = 0;
    this.phase = 'playing';
    this.phaseTimer = 0;
    this.spawnTimer = 1.2;
    this.lightningTimer = 1.4;
    this.invulnTimer = 1.0;
    this.isNocked = false;
    this.demogorgonRef = null;
    this.clearEntities();
    this.archer.resetAppearance();

    const stage = STAGES[this.stageIndex];
    this.showEventBanner(`STAGE ${idx + 1}: ${stage.name}`);
    this.audio.setMusicMode(stage.isStorm ? 'storm' : 'playing', idx);

    if (stage.id === 'demogorgon') {
      const cfg = DIFFICULTIES[this.difficulty];
      const boss = this.factory.createMonster('demogorgon', 1, cfg.speedMultiplier, cfg.demogorgonHp);
      this.scene.add(boss.mesh);
      this.monsters.push(boss);
      this.demogorgonRef = boss;
      this.world.triggerLightningBolt(boss.x);
      this.audio.playThunder();
    }
    this.emitHud();
  }

  private showEventBanner(text: string): void {
    this.lastEventText = text;
    this.eventTextTimer = 2.6;
  }

  private addScore(points: number): void {
    const mult = DIFFICULTIES[this.difficulty].scoreMultiplier;
    this.score += Math.round(points * mult);
    if (this.score > this.hiScore) {
      this.hiScore = this.score;
      this.saveHiScore(this.hiScore);
    }
  }

  private updateGroundQuiverVisuals(): void {
    const cfg = DIFFICULTIES[this.difficulty];
    const reserveCount = Math.min(4, Math.max(0, Math.floor((this.arrowsTotal - 1) / cfg.arrowsPerQuiver)));
    this.archer.setReserveQuiversVisible(reserveCount);
  }

  private fireArrow(): void {
    if (this.arrowsTotal <= 0) {
      this.triggerDeath('out_of_arrows');
      return;
    }

    this.arrowsTotal--;
    this.updateGroundQuiverVisuals();
    this.isNocked = false;
    this.audio.playShoot();

    const spawnPos = this.archer.getArrowSpawnWorldPosition();
    const dir = this.archer.getAimDirection();
    const speed = 26.5;

    const mesh = this.factory.createArrowMesh();
    mesh.position.set(spawnPos.x, spawnPos.y, 0);
    mesh.rotation.z = Math.atan2(dir.y, dir.x);
    this.scene.add(mesh);

    this.arrows.push({
      mesh,
      x: spawnPos.x,
      y: spawnPos.y,
      z: 0,
      vx: dir.x * speed,
      vy: dir.y * speed,
      age: 0,
      stuck: false,
    });

    this.emitHud();
  }

  private clearEntities(): void {
    for (const m of this.monsters) this.scene.remove(m.mesh);
    this.monsters = [];
    this.demogorgonRef = null;

    for (const a of this.arrows) this.scene.remove(a.mesh);
    this.arrows = [];

    for (const p of this.enemyProjectiles) this.scene.remove(p.mesh);
    this.enemyProjectiles = [];
  }

  private triggerDeath(cause: DeathCause): void {
    if (this.phase !== 'playing') return;
    this.deathCause = cause;
    this.phase = 'dying';
    this.phaseTimer = 2.6;
    this.isNocked = false;
    this.isRunning = false;
    this.cameraShake = 0.65;

    this.archer.startDeath(cause);
    this.audio.playDeath(cause);

    // Classic 1983 crimson arterial burst or yellow melt sparks!
    const burstColor =
      cause === 'snake' ? 0xffe042 : cause === 'wyrm' ? 0xff5722 : cause === 'demogorgon' ? 0x93c5fd : 0xb91c1c;
    const burst = this.factory.createBurst(
      this.scene,
      new THREE.Vector3(0, 1.55, 0.2),
      burstColor,
      36,
      5.5,
      12.5,
      1.25
    );
    this.bursts.push(burst);
    if (cause !== 'out_of_arrows' && cause !== 'snake') {
      this.world.addBloodSplatter((Math.random() - 0.5) * 0.8);
    }

    this.emitHud();
  }

  private completeStage(): void {
    const cfg = DIFFICULTIES[this.difficulty];
    this.stageBonus = this.arrowsTotal * STAGE_SCORES.unusedArrow;
    this.addScore(this.stageBonus);

    this.clearEntities();
    this.isNocked = false;
    this.isRunning = false;

    if (this.stageIndex >= STAGES.length - 1) {
      // VANQUISHED THE DEMOGORGON — FULL VICTORY FINALE!
      this.phase = 'victory';
      this.phaseTimer = 0;
      this.fireworkTimer = 0.2;
      this.world.setVictorySky(true);
      this.audio.setMusicMode('victory', this.stageIndex);
      this.audio.playStageClear();
      this.showEventBanner('THE DEMOGORGON IS VANQUISHED!');
      this.emitHud();
      return;
    }

    // Standard stage clear celebration + quiver replenishment check
    this.phase = 'stage_clear';
    this.phaseTimer = 3.1;
    this.audio.playStageClear();

    const replenished = cfg.replenishStages.includes(this.stageIndex);
    if (replenished) {
      this.arrowsTotal = cfg.startingArrows;
      this.updateGroundQuiverVisuals();
      this.showEventBanner(`TRIAL CLEARED! +${this.stageBonus} BONUS · QUIVERS REPLENISHED`);
    } else {
      this.showEventBanner(`TRIAL CLEARED! +${this.stageBonus} ARROW BONUS`);
    }
    this.emitHud();
  }

  private loop = (timestamp: number): void => {
    this.rafId = requestAnimationFrame(this.loop);

    const dt = Math.min(0.05, Math.max(0.001, (timestamp - this.lastTimestamp) / 1000));
    this.lastTimestamp = timestamp;

    if (!this.isPaused) {
      this.elapsed += dt;
      this.update(dt);
    }

    if (this.composer && this.quality === 'high') {
      this.composer.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  };

  private update(dt: number): void {
    const stage = STAGES[this.stageIndex];
    const cfg = DIFFICULTIES[this.difficulty];

    if (this.eventTextTimer > 0) {
      this.eventTextTimer -= dt;
      if (this.eventTextTimer <= 0) {
        this.lastEventText = null;
      }
    }

    if (this.invulnTimer > 0) {
      this.invulnTimer = Math.max(0, this.invulnTimer - dt);
    }

    // Update bursts (blood, sparks, fire explosions)
    for (let i = this.bursts.length - 1; i >= 0; i--) {
      const b = this.bursts[i];
      b.age += dt;
      if (b.age >= b.maxAge) {
        this.scene.remove(b.points);
        b.points.geometry.dispose();
        (b.points.material as THREE.Material).dispose();
        this.bursts.splice(i, 1);
        continue;
      }
      const attr = b.points.geometry.attributes.position as THREE.BufferAttribute;
      for (let j = 0; j < attr.count; j++) {
        b.velocities[j * 3 + 1] -= b.gravity * dt;
        const nx = attr.getX(j) + b.velocities[j * 3] * dt;
        const ny = Math.max(0.03, attr.getY(j) + b.velocities[j * 3 + 1] * dt);
        const nz = attr.getZ(j) + b.velocities[j * 3 + 2] * dt;
        attr.setXYZ(j, nx, ny, nz);
      }
      attr.needsUpdate = true;
      (b.points.material as THREE.PointsMaterial).opacity = Math.max(0, 1 - b.age / b.maxAge);
    }

    // Phase-specific behavior
    if (this.phase === 'difficulty_select') {
      // Ambient slowly gliding forest camera preview behind menu
      this.worldX += dt * 1.4;
      this.world.update(dt, this.elapsed, this.worldX, STAGES[0]);
      this.archer.update(dt, this.elapsed, 'idle', 1, 0.1, false, false);
      this.updateCamera(dt, 0);
      return;
    }

    if (this.phase === 'title_intro') {
      this.phaseTimer -= dt;
      this.world.update(dt, this.elapsed, this.worldX, STAGES[0]);
      this.archer.update(dt, this.elapsed, 'idle', 1, 0.1, false, false);
      this.updateCamera(dt, 0);
      if (this.phaseTimer <= 0) {
        this.beginStage(0);
      }
      return;
    }

    if (this.phase === 'stage_clear') {
      this.phaseTimer -= dt;
      this.world.update(dt, this.elapsed, this.worldX, stage);
      this.archer.update(dt, this.elapsed, 'victory_dance', 1, 0.2, false, false);
      this.updateCamera(dt, 0);
      if (this.phaseTimer <= 0) {
        this.beginStage(this.stageIndex + 1);
      }
      return;
    }

    if (this.phase === 'victory') {
      this.fireworkTimer -= dt;
      if (this.fireworkTimer <= 0) {
        this.world.spawnFirework();
        this.audio.playFirework();
        this.fireworkTimer = 0.35 + Math.random() * 0.45;
      }
      this.world.update(dt, this.elapsed, this.worldX, stage);
      this.archer.update(dt, this.elapsed, 'victory_dance', 1, 0.2, false, false);
      this.updateCamera(dt, 0);
      return;
    }

    if (this.phase === 'dying') {
      this.phaseTimer -= dt;
      this.world.update(dt, this.elapsed, this.worldX, stage);
      this.archer.update(dt, this.elapsed, 'dying', this.facing, this.aimElevationRad, false, false);
      this.updateCamera(dt, 0);
      if (this.phaseTimer <= 0) {
        if (this.deathCause === 'out_of_arrows' || this.lives <= 1) {
          this.lives = 0;
          this.phase = 'game_over';
          this.audio.setMusicMode('idle', this.stageIndex);
          this.emitHud();
        } else {
          // Respawn with stage kill count preserved (authentic C64 rule!)
          this.lives--;
          this.clearEntities();
          this.archer.resetAppearance();
          this.phase = 'playing';
          this.invulnTimer = 2.0;
          this.spawnTimer = 1.4;
          if (stage.id === 'demogorgon') {
            const boss = this.factory.createMonster(
              'demogorgon',
              Math.random() < 0.5 ? -1 : 1,
              cfg.speedMultiplier,
              cfg.demogorgonHp
            );
            this.scene.add(boss.mesh);
            this.monsters.push(boss);
            this.demogorgonRef = boss;
          }
          this.emitHud();
        }
      }
      return;
    }

    if (this.phase === 'game_over') {
      this.world.update(dt, this.elapsed, this.worldX, stage);
      this.archer.update(dt, this.elapsed, 'dying', this.facing, this.aimElevationRad, false, false);
      this.updateCamera(dt, 0);
      return;
    }

    // === PLAYING PHASE ===
    let runDelta = 0;
    const horiz = (this.input.right ? 1 : 0) - (this.input.left ? 1 : 0);

    // Adjust bow aim elevation up/down
    const aimSpeed = 1.65;
    if (this.input.up) {
      this.aimElevationRad = Math.min(Math.PI * 0.48, this.aimElevationRad + aimSpeed * dt);
    }
    if (this.input.down) {
      this.aimElevationRad = Math.max(-0.14, this.aimElevationRad - aimSpeed * dt);
    }

    // Handle running vs rooted aiming (authentic C64 tension!)
    if (horiz !== 0) {
      this.input.dirHoldTime += dt;
      if (this.isNocked && this.aimMode === 'authentic') {
        // Holding direction > 0.24s breaks aim & sprints to escape danger!
        if (this.input.dirHoldTime > 0.24 || this.input.shift) {
          this.isNocked = false;
          this.facing = horiz > 0 ? 1 : -1;
        }
      } else {
        this.isNocked = false;
        this.facing = horiz > 0 ? 1 : -1;
      }
    }

    if (!this.isNocked && horiz !== 0) {
      this.isRunning = true;
      const runSpeed = 9.4;
      runDelta = horiz * runSpeed * dt;
      this.worldX += runDelta;

      this.footstepTimer -= dt;
      if (this.footstepTimer <= 0) {
        this.audio.playFootstep();
        this.footstepTimer = 0.24;
      }
    } else {
      this.isRunning = false;
    }

    const archerState: ArcherAnimState = this.isRunning
      ? 'running'
      : this.isNocked
      ? 'aiming'
      : 'idle';

    this.archer.update(
      dt,
      this.elapsed,
      archerState,
      this.facing,
      this.aimElevationRad,
      this.isNocked,
      true
    );

    // Storm lightning cycle during Demogorgon battle
    if (stage.isStorm) {
      this.lightningTimer -= dt;
      if (this.lightningTimer <= 0) {
        const strikeX = this.demogorgonRef ? this.demogorgonRef.x : (Math.random() - 0.5) * 14;
        this.world.triggerLightningBolt(strikeX);
        this.audio.playThunder();
        this.cameraShake = Math.max(this.cameraShake, 0.3);
        this.lightningTimer = 2.4 + Math.random() * 1.5;
      }
    }

    // Spawn stage monsters
    this.updateSpawning(dt, stage.id, cfg.speedMultiplier, cfg.spawnRateMultiplier);

    // Update monsters, arrows, enemy projectiles
    this.updateArrows(dt, runDelta);
    this.updateMonsters(dt, runDelta, stage.isStorm);
    this.updateEnemyProjectiles(dt, runDelta);

    // Check out of arrows condition (only once all fired arrows have resolved!)
    if (this.arrowsTotal === 0 && this.arrows.length === 0 && this.phase === 'playing') {
      const quota = cfg.quotas[stage.id];
      if (this.killsCurrent < quota) {
        this.triggerDeath('out_of_arrows');
      }
    }

    this.world.update(dt, this.elapsed, this.worldX, stage);
    this.updateCamera(dt, runDelta);

    // Throttle React HUD snapshots to ~20Hz for smooth zero-jank UI updates
    this.hudEmitTimer += dt;
    if (this.hudEmitTimer >= 0.05) {
      this.hudEmitTimer = 0;
      this.emitHud();
    }
  }

  private updateSpawning(
    dt: number,
    stageId: string,
    speedMult: number,
    spawnMult: number
  ): void {
    if (stageId === 'demogorgon') return;

    const maxConcurrent = stageId === 'wyrms' ? 1 : stageId === 'snakes' ? 2 : 3;
    const activeLiving = this.monsters.filter((m) => !m.isDying).length;
    if (activeLiving >= maxConcurrent) return;

    this.spawnTimer -= dt * spawnMult;
    if (this.spawnTimer > 0) return;

    const spawnSide: -1 | 1 = Math.random() < 0.5 ? -1 : 1;
    let kind: MonsterKind = 'spider';

    if (stageId === 'spiders') kind = 'spider';
    else if (stageId === 'wasps') kind = 'wasp';
    else if (stageId === 'frogs') kind = 'frog';
    else if (stageId === 'wyrms') kind = 'wyrm';
    else if (stageId === 'phantoms') {
      const hasPhantom = this.monsters.some((m) => m.kind === 'phantom' && !m.isDying);
      kind = !hasPhantom && Math.random() < 0.45 ? 'phantom' : 'skeleton';
    } else if (stageId === 'snakes') {
      kind = 'snake';
    }

    const monster = this.factory.createMonster(kind, spawnSide, speedMult);
    this.scene.add(monster.mesh);
    this.monsters.push(monster);
    this.audio.playMonsterCue(stageId as typeof STAGES[number]['id']);

    this.spawnTimer = (stageId === 'wyrms' ? 3.2 : 1.7 + Math.random() * 1.4) / spawnMult;
  }

  private updateArrows(dt: number, runDelta: number): void {
    const cfg = DIFFICULTIES[this.difficulty];
    const stage = STAGES[this.stageIndex];
    const quota = cfg.quotas[stage.id];

    for (let i = this.arrows.length - 1; i >= 0; i--) {
      const a = this.arrows[i];
      a.age += dt;
      a.x -= runDelta;

      if (!a.stuck) {
        a.vy -= GRAVITY * 0.42 * dt;
        a.x += a.vx * dt;
        a.y += a.vy * dt;
        a.mesh.position.set(a.x, a.y, a.z);
        a.mesh.rotation.z = Math.atan2(a.vy, a.vx);

        // Stick arrow into mossy forest floor if missed low
        if (a.y <= 0.08) {
          a.y = 0.08;
          a.stuck = true;
          a.age = 0;
        }
      }

      // Check collision against living monsters!
      let consumed = false;
      if (!a.stuck) {
        for (const m of this.monsters) {
          if (m.isDying) continue;

          // WYRM SPECIAL RULE: Headshot kills; body hit awards points only!
          if (m.kind === 'wyrm' && m.headNode) {
            const headPos = new THREE.Vector3();
            m.headNode.getWorldPosition(headPos);
            const distHead = Math.hypot(a.x - headPos.x, a.y - headPos.y);
            if (distHead < 1.15) {
              this.killMonster(m, STAGE_SCORES.wyrmHead, 0xffaa00);
              consumed = true;
              break;
            }
            const distBody = Math.hypot(a.x - m.x, a.y - m.y);
            if (distBody < 1.55) {
              this.addScore(STAGE_SCORES.wyrmBody);
              m.hitFlashTimer = 0.25;
              this.audio.playHit(false);
              this.showEventBanner('BODY HIT +250 — AIM FOR THE DRAGON’S HEAD!');
              this.bursts.push(
                this.factory.createBurst(this.scene, new THREE.Vector3(a.x, a.y, 0.2), 0xffcc44, 14, 5, 8, 0.45)
              );
              consumed = true;
              break;
            }
            continue;
          }

          // DEMOGORGON BOSS HIT CHECK
          if (m.kind === 'demogorgon') {
            const headPos = new THREE.Vector3(m.x, m.y + 4.35, 0);
            if (m.headNode) m.headNode.getWorldPosition(headPos);
            const distHead = Math.hypot(a.x - headPos.x, a.y - headPos.y);
            const distBody = Math.hypot(a.x - m.x, a.y - (m.y + 2.5));
            if (distHead < 1.35 || distBody < 1.5) {
              const isHeadshot = distHead < 1.35;
              m.hp -= isHeadshot ? 2 : 1;
              m.hitFlashTimer = 0.35;
              this.cameraShake = 0.45;
              this.world.triggerLightningBolt(m.x);
              this.audio.playThunder();

              if (m.hp <= 0) {
                this.killMonster(m, STAGE_SCORES.demogorgonKill, 0xffe066);
              } else {
                this.addScore(STAGE_SCORES.demogorgonHit);
                this.audio.playHit(true);
                this.showEventBanner(
                  isHeadshot ? 'CRITICAL BROW STRIKE! DEMOGORGON STAGGERS!' : 'DEMOGORGON STRUCK!'
                );
                this.bursts.push(
                  this.factory.createBurst(
                    this.scene,
                    new THREE.Vector3(a.x, a.y, 0.3),
                    0x93c5fd,
                    26,
                    7,
                    6,
                    0.65
                  )
                );
                // Demogorgon teleports/shifts in the darkness after being struck!
                const nextSide: -1 | 1 = m.x > 0 ? -1 : 1;
                m.x = nextSide * (7.5 + Math.random() * 4.5);
                m.dir = nextSide > 0 ? -1 : 1;
                m.mesh.rotation.y = m.dir === 1 ? 0 : Math.PI;
              }
              consumed = true;
              break;
            }
            continue;
          }

          // Standard creature center hitbox
          const centerY =
            m.kind === 'spider'
              ? m.y + 0.65
              : m.kind === 'frog'
              ? m.y + 0.65
              : m.kind === 'skeleton'
              ? m.y + 1.3
              : m.kind === 'phantom'
              ? m.y + 1.7
              : m.kind === 'snake'
              ? m.y + 2.1
              : m.y;

          const dist = Math.hypot(a.x - m.x, a.y - centerY);
          if (dist < m.radius + 0.48) {
            const pts =
              m.kind === 'spider'
                ? STAGE_SCORES.spider
                : m.kind === 'wasp'
                ? STAGE_SCORES.wasp
                : m.kind === 'frog'
                ? STAGE_SCORES.frog
                : m.kind === 'skeleton'
                ? STAGE_SCORES.skeleton
                : m.kind === 'phantom'
                ? STAGE_SCORES.phantom
                : STAGE_SCORES.snake;
            const burstCol =
              m.kind === 'phantom'
                ? 0xf472b6
                : m.kind === 'snake'
                ? 0xfacc15
                : 0xffffff;
            this.killMonster(m, pts, burstCol);
            consumed = true;
            break;
          }
        }
      }

      if (consumed || Math.abs(a.x) > 28 || a.y > 22 || (a.stuck && a.age > 2.2) || a.age > 4.5) {
        this.scene.remove(a.mesh);
        this.arrows.splice(i, 1);
      }
    }

    // Check stage completion!
    if (this.phase === 'playing' && this.killsCurrent >= quota) {
      this.completeStage();
    }
  }

  private killMonster(m: MonsterEntity, points: number, burstColor: number): void {
    m.isDying = true;
    m.deathAge = 0;
    this.killsCurrent++;
    this.addScore(points);
    this.audio.playHit(true);
    this.cameraShake = Math.max(this.cameraShake, 0.22);

    // Classic C64 starburst white flash + creature burst
    const pos = new THREE.Vector3(m.x, m.y + 1.0, 0.3);
    this.bursts.push(this.factory.createBurst(this.scene, pos, 0xffffff, 18, 7.5, 4, 0.42));
    this.bursts.push(this.factory.createBurst(this.scene, pos, burstColor, 24, 5.2, 10, 0.72));
    this.emitHud();
  }

  private updateMonsters(dt: number, runDelta: number, isStorm: boolean): void {
    const flash = this.world.getLightningFlash();

    for (let i = this.monsters.length - 1; i >= 0; i--) {
      const m = this.monsters[i];
      m.age += dt;
      m.x -= runDelta;

      if (m.isDying) {
        m.deathAge += dt;
        const s = Math.max(0.01, 1 - m.deathAge * 2.4);
        m.mesh.scale.set(s, s, s);
        m.mesh.rotation.z += dt * 7;
        m.mesh.position.set(m.x, m.y + m.deathAge * 1.4, m.z);
        if (m.deathAge > 0.42) {
          this.scene.remove(m.mesh);
          this.monsters.splice(i, 1);
        }
        continue;
      }

      // Hit flash emissive feedback
      if (m.hitFlashTimer > 0) {
        m.hitFlashTimer = Math.max(0, m.hitFlashTimer - dt);
        for (const mat of m.bodyMaterials) {
          mat.emissive.setHex(m.hitFlashTimer > 0 ? 0xffffff : 0x000000);
          mat.emissiveIntensity = m.hitFlashTimer > 0 ? 0.9 : 0;
        }
      }

      // Authentic C64 Running Escape Rule:
      // If you run far enough away from non-boss monsters (except frogs!), they drop off-screen!
      if (m.kind !== 'demogorgon' && m.kind !== 'frog' && Math.abs(m.x) > 22) {
        this.scene.remove(m.mesh);
        this.monsters.splice(i, 1);
        continue;
      }

      // Always face toward the archer
      m.dir = m.x > 0 ? -1 : 1;
      m.mesh.rotation.y = m.dir === 1 ? 0 : Math.PI;

      // Species-specific lifelike movement & animation
      if (m.kind === 'spider') {
        m.x += m.dir * Math.abs(m.vx) * dt;
        // Scuttling 8-leg animation
        for (let l = 0; l < m.limbs.length; l++) {
          m.limbs[l].rotation.z = Math.sin(m.age * 20 + l * 1.6) * 0.35;
        }
      } else if (m.kind === 'wasp') {
        m.x += m.dir * Math.abs(m.vx) * dt;
        // Swoop dive when closing in on the archer!
        const distX = Math.abs(m.x);
        const targetY = distX < 6.5 ? 1.55 : m.baseY + Math.sin(m.age * 4.5 + m.animPhase) * 1.3;
        m.y += (targetY - m.y) * Math.min(1, dt * 3.4);
        // Blurring rapid wingbeat
        for (let w = 0; w < m.wings.length; w++) {
          const sign = w === 0 ? 1 : -1;
          m.wings[w].rotation.x = sign * Math.sin(m.age * 52) * 0.85;
        }
      } else if (m.kind === 'frog') {
        // Frogs leap aggressively even when archer runs!
        m.vy -= GRAVITY * 0.72 * dt;
        m.x += m.vx * dt;
        m.y += m.vy * dt;
        if (m.y <= 0) {
          m.y = 0;
          // Spring into next leap toward archer
          m.vy = 7.4 + Math.random() * 2.8;
          m.vx = m.dir * (4.2 + Math.random() * 1.6) * DIFFICULTIES[this.difficulty].speedMultiplier;
          this.audio.playMonsterCue('frogs');
        }
        const airStretch = Math.min(1, Math.max(0, m.y * 0.25));
        for (const limb of m.limbs) {
          limb.rotation.z = airStretch * 0.9;
        }
      } else if (m.kind === 'wyrm') {
        // Majestic swooping dragon flight across the night sky
        m.x += m.vx * dt;
        if (m.x < -14) m.vx = Math.abs(m.vx);
        if (m.x > 14) m.vx = -Math.abs(m.vx);
        m.dir = m.vx >= 0 ? 1 : -1;
        m.mesh.rotation.y = m.dir === 1 ? 0 : Math.PI;
        m.y = m.baseY + Math.sin(m.age * 2.1 + m.animPhase) * 1.65;

        for (let w = 0; w < m.wings.length; w++) {
          const s = w === 0 ? 1 : -1;
          m.wings[w].rotation.x = s * (0.25 + Math.sin(m.age * 7.2) * 0.65);
        }
        for (let t = 0; t < m.limbs.length; t++) {
          m.limbs[t].position.y = Math.sin(m.age * 6 - t * 0.8) * 0.28;
        }

        // Breathe fire down toward archer!
        m.attackCooldown -= dt;
        if (m.attackCooldown <= 0 && Math.abs(m.x) < 11) {
          m.attackCooldown = 2.6 + Math.random() * 1.2;
          const headPos = new THREE.Vector3(m.x, m.y, 0);
          if (m.headNode) m.headNode.getWorldPosition(headPos);
          this.spawnEnemyProjectile('fire', headPos.x, headPos.y, 0, 1.35, 8.2);
          this.audio.playMonsterCue('wyrms');
        }
      } else if (m.kind === 'skeleton') {
        m.x += m.dir * Math.abs(m.vx) * dt;
        if (m.limbs.length >= 2) {
          m.limbs[0].rotation.z = Math.sin(m.age * 8) * 0.55;
          m.limbs[1].rotation.z = -Math.sin(m.age * 8) * 0.55;
        }
      } else if (m.kind === 'phantom') {
        m.x += m.dir * Math.abs(m.vx) * dt;
        m.y = m.baseY + Math.sin(m.age * 2.6 + m.animPhase) * 0.9;
        // Eerie ghostly pulsing transparency
        if (m.bodyMaterials[0]) {
          m.bodyMaterials[0].opacity = 0.42 + Math.sin(m.age * 4.5) * 0.28;
        }
      } else if (m.kind === 'snake') {
        // Cobra approaches to mid-range, sways hypnotically, spits venom on odd cycles!
        if (Math.abs(m.x) > 5.8) {
          m.x += m.dir * Math.abs(m.vx) * dt;
        }
        // Sinuous swaying body segments
        for (let s = 0; s < m.limbs.length; s++) {
          m.limbs[s].position.x = Math.sin(m.age * 5 + s * 0.65) * 0.22;
        }
        if (m.headNode) {
          m.headNode.position.x = 0.25 + Math.sin(m.age * 4) * 0.16;
        }

        m.attackCooldown -= dt;
        if (m.attackCooldown <= 0 && Math.abs(m.x) < 12) {
          m.cycleCount++;
          m.attackCooldown = 2.0 + Math.random() * 0.8;
          // Authentic C64 snake pattern: spits venom on odd cycles, rests on even!
          if (m.cycleCount % 2 === 1) {
            const headPos = new THREE.Vector3(m.x, 3.0, 0);
            if (m.headNode) m.headNode.getWorldPosition(headPos);
            this.spawnEnemyProjectile('venom', headPos.x, headPos.y, 0, 1.35, 9.2);
            this.audio.playMonsterCue('snakes');
          }
        }
      } else if (m.kind === 'demogorgon') {
        // Towering Demon King stalking in the pitch-black storm!
        m.stateTimer += dt;
        m.x += m.dir * Math.abs(m.vx) * 0.72 * dt;
        if (Math.abs(m.x) < 3.6) {
          // Keeps ominous distance unless archer runs right into him
          m.x = Math.sign(m.x || 1) * 3.6;
        }
        m.y = 0.25 + Math.sin(m.age * 2.2) * 0.35;

        for (let w = 0; w < m.wings.length; w++) {
          const s = w === 0 ? 1 : -1;
          m.wings[w].rotation.y = s * (0.35 + Math.sin(m.age * 3.8) * 0.35);
        }

        // Authentic C64 darkness mechanic: Demogorgon is shrouded in blackness,
        // revealed stark and terrifying when lightning flashes!
        const vis = isStorm ? Math.min(1, 0.04 + flash * 1.15) : 1;
        m.mesh.visible = vis > 0.06;
        for (const mat of m.bodyMaterials) {
          mat.opacity = vis;
          mat.transparent = vis < 0.99;
        }
        // Subtle eerie eye glint even in darkness so attentive players have a faint cue
        for (const em of m.eyeMaterials) {
          em.color.setHex(flash > 0.2 ? 0xffef5c : 0x552200);
        }

        // Hurls storm lightning bolts periodically!
        m.attackCooldown -= dt;
        if (m.attackCooldown <= 0) {
          m.attackCooldown = 2.9 + Math.random() * 1.4;
          this.spawnEnemyProjectile('bolt', m.x, m.y + 3.6, 0, 1.4, 8.8);
        }
      }

      m.mesh.position.set(m.x, m.y, m.z);

      // Check lethal contact with the Archer!
      if (this.invulnTimer <= 0) {
        const archerDist = Math.hypot(m.x, Math.max(0, m.y - 1.35));
        const lethalRange = m.kind === 'demogorgon' ? 1.85 : 1.08;
        if (archerDist < lethalRange) {
          const cause: DeathCause =
            m.kind === 'skeleton' ? 'phantom' : (m.kind as DeathCause);
          this.triggerDeath(cause);
          return;
        }
      }
    }
  }

  private spawnEnemyProjectile(
    kind: 'fire' | 'venom' | 'bolt',
    sx: number,
    sy: number,
    tx: number,
    ty: number,
    speed: number
  ): void {
    const dx = tx - sx;
    const dy = ty - sy;
    const len = Math.max(0.01, Math.hypot(dx, dy));
    const mesh = this.factory.createEnemyProjectile(kind);
    mesh.position.set(sx, sy, 0);
    this.scene.add(mesh);

    this.enemyProjectiles.push({
      mesh,
      kind,
      x: sx,
      y: sy,
      z: 0,
      vx: (dx / len) * speed,
      vy: (dy / len) * speed,
      age: 0,
      radius: kind === 'fire' ? 0.55 : 0.42,
    });
  }

  private updateEnemyProjectiles(dt: number, runDelta: number): void {
    for (let i = this.enemyProjectiles.length - 1; i >= 0; i--) {
      const p = this.enemyProjectiles[i];
      p.age += dt;
      p.x += p.vx * dt - runDelta;
      p.y += p.vy * dt;
      if (p.kind === 'venom') {
        p.vy -= 3.2 * dt; // Slight arc for cobra venom!
      }
      p.mesh.position.set(p.x, p.y, p.z);

      // Hit archer?
      if (this.invulnTimer <= 0) {
        const dist = Math.hypot(p.x, p.y - 1.25);
        if (dist < p.radius + 0.55) {
          const cause: DeathCause =
            p.kind === 'fire' ? 'wyrm' : p.kind === 'venom' ? 'snake' : 'demogorgon';
          this.scene.remove(p.mesh);
          this.enemyProjectiles.splice(i, 1);
          this.triggerDeath(cause);
          return;
        }
      }

      if (p.y <= 0.08 || Math.abs(p.x) > 26 || p.age > 5) {
        // Splat burst when hitting ground!
        if (p.y <= 0.1) {
          const col = p.kind === 'fire' ? 0xff6a00 : p.kind === 'venom' ? 0xa3e635 : 0x93c5fd;
          this.bursts.push(
            this.factory.createBurst(this.scene, new THREE.Vector3(p.x, 0.15, 0), col, 12, 3.8, 9, 0.45)
          );
        }
        this.scene.remove(p.mesh);
        this.enemyProjectiles.splice(i, 1);
      }
    }
  }

  private updateCamera(dt: number, runDelta: number): void {
    // Subtle dynamic camera lead & shake for tactile 3D immersion
    const targetX = this.isRunning ? this.facing * 1.15 : 0;
    const targetZ = this.phase === 'dying' ? 13.5 : this.phase === 'victory' ? 14.8 : 16.4;
    const targetY = this.phase === 'dying' ? 2.8 : 3.5;

    this.camera.position.x += (targetX - this.camera.position.x) * Math.min(1, dt * 3.5);
    this.camera.position.y += (targetY - this.camera.position.y) * Math.min(1, dt * 3.5);
    this.camera.position.z += (targetZ - this.camera.position.z) * Math.min(1, dt * 3.5);

    if (this.cameraShake > 0) {
      this.cameraShake = Math.max(0, this.cameraShake - dt * 1.8);
      this.camera.position.x += (Math.random() - 0.5) * this.cameraShake * 0.55;
      this.camera.position.y += (Math.random() - 0.5) * this.cameraShake * 0.4;
    }

    const lookOffset = runDelta * 0.15;
    this.camera.lookAt(this.camera.position.x * 0.35 + lookOffset, 3.15, 0);
  }

  private emitHud(): void {
    const cfg = DIFFICULTIES[this.difficulty];
    const stage = STAGES[this.stageIndex];
    const reserveQuivers = Math.min(
      4,
      Math.max(0, Math.floor((this.arrowsTotal - 1) / cfg.arrowsPerQuiver))
    );
    const arrowsInCurrent =
      this.arrowsTotal === 0
        ? 0
        : ((this.arrowsTotal - 1) % cfg.arrowsPerQuiver) + 1;

    this.onHudUpdate({
      phase: this.phase,
      difficulty: this.difficulty,
      stageIndex: this.stageIndex,
      stageId: stage.id,
      stageName: stage.name,
      stageSubtitle: stage.subtitle,
      stageTip: stage.tip,
      score: this.score,
      hiScore: this.hiScore,
      arrowsTotal: this.arrowsTotal,
      maxArrows: cfg.startingArrows,
      quiversRemaining: reserveQuivers,
      arrowsInCurrentQuiver: arrowsInCurrent,
      arrowsPerQuiver: cfg.arrowsPerQuiver,
      lives: this.lives,
      killsCurrent: this.killsCurrent,
      killsRequired: cfg.quotas[stage.id],
      isNocked: this.isNocked,
      isRunning: this.isRunning,
      aimAngleDeg: Math.round((this.aimElevationRad * 180) / Math.PI),
      facing: this.facing,
      deathCause: this.deathCause,
      stageBonus: this.stageBonus,
      lastEventText: this.lastEventText,
      demogorgonHp: this.demogorgonRef ? Math.max(0, this.demogorgonRef.hp) : 0,
      demogorgonMaxHp: cfg.demogorgonHp,
      isPaused: this.isPaused,
      muted: this.audio.isMuted(),
      aimMode: this.aimMode,
      quality: this.quality,
      worldX: this.worldX,
    });
  }

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('resize', this.handleResize);
    this.resizeObserver?.disconnect();
    this.audio.dispose();
    this.world.dispose();
    this.textures.dispose();
    this.envRT?.dispose();
    this.composer?.dispose();
    this.renderer.dispose();
  }
}
