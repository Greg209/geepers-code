export type DifficultyId = 'innocent' | 'trooper' | 'daredevil' | 'crazy';

export type StageId =
  | 'spiders'
  | 'wasps'
  | 'frogs'
  | 'wyrms'
  | 'phantoms'
  | 'snakes'
  | 'demogorgon';

export type GamePhase =
  | 'difficulty_select'
  | 'title_intro'
  | 'playing'
  | 'stage_clear'
  | 'dying'
  | 'game_over'
  | 'victory';

export type DeathCause =
  | 'spider'
  | 'wasp'
  | 'frog'
  | 'wyrm'
  | 'phantom'
  | 'snake'
  | 'demogorgon'
  | 'out_of_arrows';

export type AimMode = 'authentic' | 'modern';
export type GraphicsQuality = 'high' | 'medium';

export interface DifficultyConfig {
  id: DifficultyId;
  label: string;
  keyLabel: string;
  keyCode: string;
  altKey: string;
  description: string;
  startingArrows: number;
  maxQuivers: number;
  arrowsPerQuiver: number;
  speedMultiplier: number;
  spawnRateMultiplier: number;
  scoreMultiplier: number;
  replenishStages: number[]; // Stage indices (0-based) after which arrows replenish
  quotas: Record<StageId, number>;
  demogorgonHp: number;
}

export interface StageDefinition {
  id: StageId;
  index: number;
  name: string;
  subtitle: string;
  skyTopHex: number;
  skyHorizonHex: number;
  fogHex: number;
  fogDensity: number;
  moonElevation: number; // 0 to 1
  moonVisible: boolean;
  starIntensity: number; // 0 to 1
  ambientIntensity: number;
  moonLightIntensity: number;
  moonLightColor: number;
  groundTint: number;
  isStorm: boolean;
  tip: string;
}

export interface HudSnapshot {
  phase: GamePhase;
  difficulty: DifficultyId;
  stageIndex: number;
  stageId: StageId;
  stageName: string;
  stageSubtitle: string;
  stageTip: string;
  score: number;
  hiScore: number;
  arrowsTotal: number;
  maxArrows: number;
  quiversRemaining: number; // 0..4 reserve quivers shown flanking bottom-center
  arrowsInCurrentQuiver: number;
  arrowsPerQuiver: number;
  lives: number;
  killsCurrent: number;
  killsRequired: number;
  isNocked: boolean;
  isRunning: boolean;
  aimAngleDeg: number;
  facing: -1 | 1;
  deathCause: DeathCause | null;
  stageBonus: number;
  lastEventText: string | null;
  demogorgonHp: number;
  demogorgonMaxHp: number;
  isPaused: boolean;
  muted: boolean;
  aimMode: AimMode;
  quality: GraphicsQuality;
  worldX: number;
}
