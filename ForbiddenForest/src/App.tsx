import React, { useEffect, useRef, useState } from 'react';
import {
  Crosshair,
  HelpCircle,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { DIFFICULTIES, DIFFICULTY_ORDER, STAGES } from './game/config';
import { ForbiddenForestEngine } from './game/engine';
import { DeathCause, HudSnapshot } from './game/types';

function formatScore(n: number): string {
  return String(Math.max(0, Math.floor(n))).padStart(8, '0');
}

function getDeathLabel(cause: DeathCause | null): string {
  switch (cause) {
    case 'spider':
      return 'Devoured by a Giant Forest Spider!';
    case 'wasp':
      return 'Stung fatally by a Killer Wasp!';
    case 'frog':
      return 'Crushed beneath a Giant Leaping Frog!';
    case 'wyrm':
      return 'Incinerated by the Winged Wyrm’s fire!';
    case 'phantom':
      return 'Claimed by the Phantom’s Skeletal Horde!';
    case 'snake':
      return 'Dissolved by the Giant Cobra’s acid venom!';
    case 'demogorgon':
      return 'Obliterated by the Demogorgon in the storm!';
    case 'out_of_arrows':
      return 'Your quivers ran dry in the Forbidden Forest!';
    default:
      return 'You perished in the Forbidden Forest.';
  }
}

const INITIAL_HUD: HudSnapshot = {
  phase: 'difficulty_select',
  difficulty: 'trooper',
  stageIndex: 0,
  stageId: 'spiders',
  stageName: STAGES[0].name,
  stageSubtitle: STAGES[0].subtitle,
  stageTip: STAGES[0].tip,
  score: 0,
  hiScore: 0,
  arrowsTotal: 50,
  maxArrows: 50,
  quiversRemaining: 4,
  arrowsInCurrentQuiver: 10,
  arrowsPerQuiver: 10,
  lives: 3,
  killsCurrent: 0,
  killsRequired: 8,
  isNocked: false,
  isRunning: false,
  aimAngleDeg: 5,
  facing: 1,
  deathCause: null,
  stageBonus: 0,
  lastEventText: null,
  demogorgonHp: 0,
  demogorgonMaxHp: 3,
  isPaused: false,
  muted: false,
  aimMode: 'authentic',
  quality: 'high',
  worldX: 0,
};

export const App: React.FC = () => {
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<ForbiddenForestEngine | null>(null);
  const helpDialogRef = useRef<HTMLDialogElement | null>(null);
  const [hud, setHud] = useState<HudSnapshot>(INITIAL_HUD);

  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;

    const engine = new ForbiddenForestEngine(host, (snapshot) => {
      setHud(snapshot);
    });
    engineRef.current = engine;

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const openHelp = () => {
    if (hud.phase === 'playing' && !hud.isPaused) {
      engineRef.current?.togglePause();
    }
    helpDialogRef.current?.showModal();
  };

  const closeHelp = () => {
    helpDialogRef.current?.close();
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    engineRef.current?.triggerCanvasClick(e.clientX, e.clientY);
  };

  const showGameplayHud = hud.phase !== 'difficulty_select';
  const quotaPct = Math.min(100, Math.round((hud.killsCurrent / Math.max(1, hud.killsRequired)) * 100));

  return (
    <main className="ff-shell">
      <div
        ref={canvasHostRef}
        className="ff-canvas-host"
        onPointerDown={handleCanvasPointerDown}
        aria-label="Forbidden Forest 3D WebGL Game Viewport"
      />
      <div className="ff-vignette" aria-hidden="true" />

      {/* SCREEN 1: AUTHENTIC 1983 C64 DIFFICULTY SELECTION */}
      {hud.phase === 'difficulty_select' && (
        <section className="ff-c64-menu" aria-label="Difficulty Selection">
          <div className="ff-c64-panel">
            <div className="ff-c64-kicker">
              <span>FORBIDDEN FOREST · 3D WEBGL REMAKE</span>
              <span>HI {formatScore(hud.hiScore)}</span>
            </div>

            <p className="ff-c64-prompt">
              PLEASE REPORT YOUR LEVEL OF EXPERIENCE AND PERSONAL SKILL BY PRESSING DOWN THE
              APPROPRIATE KEY.
            </p>

            <div className="ff-diff-list">
              {DIFFICULTY_ORDER.map((id) => {
                const cfg = DIFFICULTIES[id];
                return (
                  <button
                    key={id}
                    type="button"
                    className="ff-diff-btn"
                    onClick={() => engineRef.current?.startNewGame(id)}
                  >
                    <span className="ff-diff-name">{cfg.label}</span>
                    <span className="ff-fkey-box">{cfg.keyLabel}</span>
                    <span className="ff-diff-desc">{cfg.description}</span>
                  </button>
                );
              })}
            </div>

            <div className="ff-menu-controls">
              <div>
                <kbd>SPACE</kbd> / <kbd>Z</kbd> Nock arrow, press again to fire
              </div>
              <div>
                <kbd>←</kbd>
                <kbd>→</kbd> Turn aim / Hold to sprint away
              </div>
              <div>
                <kbd>↑</kbd>
                <kbd>↓</kbd> Raise / lower bow elevation
              </div>
              <div>
                <kbd>F1</kbd>–<kbd>F7</kbd> or <kbd>1</kbd>–<kbd>4</kbd> Select difficulty
              </div>
            </div>
          </div>
        </section>
      )}

      {/* SCREEN 2: ICONIC DRIPPING BLOOD TITLE OVER LIVE 3D FOREST */}
      {hud.phase === 'title_intro' && (
        <div
          className="ff-title-overlay"
          onClick={() => engineRef.current?.triggerCanvasClick(0, 0)}
          role="button"
          tabIndex={0}
          aria-label="Start Forbidden Forest"
        >
          <h1 className="ff-blood-title">
            FORBIDDEN
            <br />
            FOREST
          </h1>
          <p className="ff-byline">by PAUL NORMAN</p>
          <p className="ff-sub-credit">
            1983 Cosmi C64 Classic · Lifelike 3D Parallax WebGL Tribute · Click or Press Space
          </p>
        </div>
      )}

      {/* TOP BAR: STAGE PROGRESS & QUICK CONTROLS */}
      {showGameplayHud && (
        <header className="ff-top-bar">
          <div className="ff-stage-card">
            <div className="ff-stage-header">
              <span className="ff-stage-badge">
                TRIAL {hud.stageIndex + 1}/{STAGES.length}
              </span>
              <span className="ff-stage-title">{hud.stageName}</span>
            </div>

            {hud.stageId === 'demogorgon' ? (
              <div className="ff-boss-hp" aria-label={`Demogorgon health ${hud.demogorgonHp}`}>
                <span style={{ fontSize: '0.72rem', color: '#fca5a5', marginRight: '0.25rem' }}>
                  DEMON KING:
                </span>
                {Array.from({ length: hud.demogorgonMaxHp }).map((_, idx) => (
                  <span
                    key={idx}
                    className={`ff-boss-pip ${idx < hud.demogorgonHp ? 'active' : ''}`}
                  />
                ))}
              </div>
            ) : (
              <div className="ff-stage-meta">
                <span>
                  SLAIN {hud.killsCurrent} / {hud.killsRequired}
                </span>
                <div className="ff-quota-bar" aria-hidden="true">
                  <div className="ff-quota-fill" style={{ width: `${quotaPct}%` }} />
                </div>
                <span style={{ color: '#94a3b8' }}>{DIFFICULTIES[hud.difficulty].label}</span>
              </div>
            )}

            <p className="ff-stage-tip">{hud.stageTip}</p>
          </div>

          <div className="ff-toolbar">
            <button
              type="button"
              className={`ff-tool-btn ${hud.aimMode === 'modern' ? 'active' : ''}`}
              onClick={() =>
                engineRef.current?.setAimMode(hud.aimMode === 'authentic' ? 'modern' : 'authentic')
              }
              title="Toggle Authentic C64 Nock/Fire vs Modern Click-to-Shoot Aim"
            >
              <Crosshair size={15} />
              <span>{hud.aimMode === 'authentic' ? 'C64 Aim' : 'Point & Shoot'}</span>
            </button>

            <button
              type="button"
              className="ff-tool-btn"
              onClick={() =>
                engineRef.current?.setQuality(hud.quality === 'high' ? 'medium' : 'high')
              }
              title="Toggle 3D Graphics Quality"
            >
              <Sparkles size={15} />
              <span>{hud.quality === 'high' ? 'Ultra 3D' : 'Balanced'}</span>
            </button>

            <button
              type="button"
              className="ff-tool-btn"
              onClick={() => engineRef.current?.toggleMute()}
              aria-label={hud.muted ? 'Unmute audio' : 'Mute audio'}
              title="Mute / Unmute (M)"
            >
              {hud.muted ? <VolumeX size={15} /> : <Volume2 size={15} />}
            </button>

            <button
              type="button"
              className="ff-tool-btn"
              onClick={openHelp}
              aria-label="Controls and game guide"
              title="Controls & Bestiary"
            >
              <HelpCircle size={15} />
            </button>

            {hud.phase === 'playing' && (
              <button
                type="button"
                className="ff-tool-btn"
                onClick={() => engineRef.current?.togglePause()}
                aria-label={hud.isPaused ? 'Resume game' : 'Pause game'}
                title="Pause (P / Esc)"
              >
                {hud.isPaused ? <Play size={15} /> : <Pause size={15} />}
              </button>
            )}
          </div>
        </header>
      )}

      {/* FLOATING EVENT / STAGE BANNER */}
      {showGameplayHud && hud.lastEventText && (
        <div className="ff-event-banner" role="status" aria-live="polite">
          {hud.lastEventText}
        </div>
      )}

      {/* TOUCH CONTROLS FOR MOBILE / TABLET */}
      {hud.phase === 'playing' && !hud.isPaused && (
        <div className="ff-touch-controls" aria-label="Touch Controls">
          <div className="ff-touch-pad">
            <div />
            <button
              type="button"
              className="ff-touch-btn"
              onPointerDown={() => engineRef.current?.setVirtualInput('up', true)}
              onPointerUp={() => engineRef.current?.setVirtualInput('up', false)}
              onPointerLeave={() => engineRef.current?.setVirtualInput('up', false)}
            >
              ▲
            </button>
            <div />
            <button
              type="button"
              className="ff-touch-btn"
              onPointerDown={() => engineRef.current?.setVirtualInput('left', true)}
              onPointerUp={() => engineRef.current?.setVirtualInput('left', false)}
              onPointerLeave={() => engineRef.current?.setVirtualInput('left', false)}
            >
              ◀
            </button>
            <button
              type="button"
              className="ff-touch-btn"
              onPointerDown={() => engineRef.current?.setVirtualInput('down', true)}
              onPointerUp={() => engineRef.current?.setVirtualInput('down', false)}
              onPointerLeave={() => engineRef.current?.setVirtualInput('down', false)}
            >
              ▼
            </button>
            <button
              type="button"
              className="ff-touch-btn"
              onPointerDown={() => engineRef.current?.setVirtualInput('right', true)}
              onPointerUp={() => engineRef.current?.setVirtualInput('right', false)}
              onPointerLeave={() => engineRef.current?.setVirtualInput('right', false)}
            >
              ▶
            </button>
          </div>
          <button
            type="button"
            className="ff-touch-fire"
            onPointerDown={() => engineRef.current?.triggerFireAction()}
          >
            {hud.isNocked ? 'FIRE' : 'NOCK'}
          </button>
        </div>
      )}

      {/* BOTTOM HUD: FAITHFUL C64 LAYOUT (SCORE LEFT | 4 FLANKING QUIVERS CENTER | HISCORE RIGHT) */}
      {showGameplayHud && (
        <footer className="ff-bottom-hud">
          <div className="ff-score-block">
            <span className="ff-score-label">SCORE</span>
            <span className="ff-score-value">{formatScore(hud.score)}</span>
          </div>

          <div className="ff-center-quivers">
            <div className="ff-archer-status">
              <span className={hud.arrowsTotal <= 8 ? 'low-arrows' : ''}>
                ARROWS {hud.arrowsTotal}
              </span>
              <span>·</span>
              {hud.isNocked ? (
                <span className="nocked">NOCKED {hud.aimAngleDeg}°</span>
              ) : hud.isRunning ? (
                <span className="running">RUNNING</span>
              ) : (
                <span>STAND</span>
              )}
              <span>·</span>
              <span className="ff-lives-row" title={`Lives: ${hud.lives}`}>
                {[0, 1, 2].map((i) => (
                  <span key={i} className={`ff-life-dot ${i >= hud.lives ? 'lost' : ''}`} />
                ))}
              </span>
            </div>

            <div className="ff-quiver-row" aria-label={`Reserve quivers: ${hud.quiversRemaining} of 4`}>
              <div className="ff-quiver-pair">
                <div className={`ff-quiver-icon ${hud.quiversRemaining < 1 ? 'empty' : ''}`} />
                <div className={`ff-quiver-icon ${hud.quiversRemaining < 2 ? 'empty' : ''}`} />
              </div>
              <div className="ff-quiver-pair">
                <div className={`ff-quiver-icon ${hud.quiversRemaining < 3 ? 'empty' : ''}`} />
                <div className={`ff-quiver-icon ${hud.quiversRemaining < 4 ? 'empty' : ''}`} />
              </div>
            </div>
          </div>

          <div className="ff-score-block right">
            <span className="ff-score-label">HISCORE</span>
            <span className="ff-score-value">{formatScore(hud.hiScore)}</span>
          </div>
        </footer>
      )}

      {/* PAUSE OVERLAY */}
      {hud.phase === 'playing' && hud.isPaused && (
        <div className="ff-center-modal" role="dialog" aria-modal="true" aria-label="Game Paused">
          <div className="ff-modal-card">
            <h2 className="ff-modal-title">FOREST PAUSED</h2>
            <p className="ff-modal-body">
              Catch your breath, archer. The shadows wait beyond the trees.
            </p>
            <div className="ff-modal-actions">
              <button
                type="button"
                className="ff-primary-btn"
                onClick={() => engineRef.current?.togglePause()}
              >
                RESUME
              </button>
              <button
                type="button"
                className="ff-secondary-btn"
                onClick={() => engineRef.current?.startNewGame(hud.difficulty)}
              >
                <RotateCcw size={14} style={{ verticalAlign: '-2px', marginRight: 6 }} />
                Restart
              </button>
              <button
                type="button"
                className="ff-secondary-btn"
                onClick={() => engineRef.current?.returnToDifficultySelect()}
              >
                Difficulty Select
              </button>
            </div>
          </div>
        </div>
      )}

      {/* GAME OVER OVERLAY */}
      {hud.phase === 'game_over' && (
        <div className="ff-center-modal" role="dialog" aria-modal="true" aria-label="Game Over">
          <div className="ff-modal-card">
            <h2 className="ff-modal-title danger">THE FOREST CLAIMS YOU</h2>
            <p className="ff-modal-body">
              {getDeathLabel(hud.deathCause)}
              <br />
              Reached <strong>Trial {hud.stageIndex + 1}: {hud.stageName}</strong> · Final Score{' '}
              <strong>{formatScore(hud.score)}</strong>
            </p>
            <div className="ff-modal-actions">
              <button
                type="button"
                className="ff-primary-btn"
                onClick={() => engineRef.current?.startNewGame(hud.difficulty)}
              >
                TRY AGAIN
              </button>
              <button
                type="button"
                className="ff-secondary-btn"
                onClick={() => engineRef.current?.returnToDifficultySelect()}
              >
                Change Difficulty
              </button>
            </div>
          </div>
        </div>
      )}

      {/* VICTORY FINALE OVERLAY (BRIGHT CYAN FIREWORKS & ARCHER DANCE VISIBLE BEHIND!) */}
      {hud.phase === 'victory' && (
        <div className="ff-center-modal victory-bg" role="dialog" aria-label="Victory">
          <div className="ff-modal-card">
            <h2 className="ff-modal-title victory">DEMOGORGON VANQUISHED!</h2>
            <p className="ff-modal-body">
              Dawn breaks over the Forbidden Forest! You survived all seven trials on{' '}
              <strong>{DIFFICULTIES[hud.difficulty].label}</strong> and achieved{' '}
              <strong>{formatScore(hud.score)}</strong> points.
            </p>
            <div className="ff-modal-actions">
              <button
                type="button"
                className="ff-primary-btn"
                onClick={() => engineRef.current?.returnToDifficultySelect()}
              >
                PLAY AGAIN
              </button>
            </div>
          </div>
        </div>
      )}

      {/* NATIVE <dialog> CONTROLS & C64 BESTIARY MODAL */}
      <dialog
        ref={helpDialogRef}
        className="ff-dialog"
        onClick={(e) => {
          if (e.target === helpDialogRef.current) closeHelp();
        }}
      >
        <div className="ff-dialog-head">
          <h2>ARCHER’S MANUAL</h2>
          <button type="button" className="ff-tool-btn" onClick={closeHelp} aria-label="Close">
            <X size={15} />
          </button>
        </div>

        <div className="ff-help-grid">
          <div className="ff-help-row">
            <span className="ff-help-key">SPACE / Z / CLICK</span>
            <span>
              <strong>Authentic C64 Mode:</strong> Press once to nock an arrow (plants your feet),
              press again to fire. Switch to <strong>Point &amp; Shoot</strong> in the top bar to
              aim directly with your mouse.
            </span>
          </div>
          <div className="ff-help-row">
            <span className="ff-help-key">← / → (A / D)</span>
            <span>
              Tap while nocked to flip facing direction. Hold (or press <strong>Shift</strong>) to
              sprint through the parallax forest and pull pursuing monsters off-screen.
            </span>
          </div>
          <div className="ff-help-row">
            <span className="ff-help-key">↑ / ↓ (W / S)</span>
            <span>Raise or lower your bow angle from ground shots up to straight overhead.</span>
          </div>
          <div className="ff-help-row">
            <span className="ff-help-key">WYRM RULE</span>
            <span>
              Hitting a Winged Wyrm’s body scores +250 points, but <strong>only a headshot</strong>{' '}
              kills it!
            </span>
          </div>
          <div className="ff-help-row">
            <span className="ff-help-key">DEMOGORGON</span>
            <span>
              In the final pitch-black storm, watch for lightning flashes to reveal the Demon King
              and pierce between his glowing eyes.
            </span>
          </div>
        </div>
      </dialog>
    </main>
  );
};
