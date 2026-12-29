import { DeathCause, StageId } from './types';

/**
 * Procedural Web Audio synthesizer paying tribute to Paul Norman's iconic 1983 C64 SID
 * Forbidden Forest soundtrack and sound effects, layered with realistic foley.
 */
export class ForestAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private musicGain: GainNode | null = null;
  private sfxGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;
  private musicTimer: number | null = null;
  private stepIndex = 0;
  private currentMode: 'idle' | 'playing' | 'storm' | 'victory' = 'idle';
  private stageIntensity = 0;
  private windNode: AudioBufferSourceNode | null = null;
  private windGain: GainNode | null = null;

  public unlock(): void {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.7;
      this.masterGain.connect(this.ctx.destination);

      this.musicGain = this.ctx.createGain();
      this.musicGain.gain.value = 0.24;
      this.musicGain.connect(this.masterGain);

      this.sfxGain = this.ctx.createGain();
      this.sfxGain.gain.value = 0.72;
      this.sfxGain.connect(this.masterGain);

      this.createNoiseBuffer();
      this.startAmbientWind();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.7, this.ctx.currentTime, 0.04);
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  private createNoiseBuffer(): void {
    if (!this.ctx) return;
    const sampleRate = this.ctx.sampleRate;
    const length = sampleRate * 2;
    const buffer = this.ctx.createBuffer(1, length, sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buffer;
  }

  private startAmbientWind(): void {
    if (!this.ctx || !this.noiseBuffer || !this.masterGain || this.windNode) return;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.loop = true;

    const filter = this.ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = 340;
    filter.Q.value = 2.5;

    const gain = this.ctx.createGain();
    gain.gain.value = 0.03;

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);
    src.start();
    this.windNode = src;
    this.windGain = gain;
  }

  public setMusicMode(mode: 'idle' | 'playing' | 'storm' | 'victory', stageIndex = 0): void {
    this.currentMode = mode;
    this.stageIntensity = stageIndex;

    if (this.windGain && this.ctx) {
      const targetWind = mode === 'storm' ? 0.14 : mode === 'playing' ? 0.045 : 0.025;
      this.windGain.gain.setTargetAtTime(targetWind, this.ctx.currentTime, 0.4);
    }

    if (this.musicTimer !== null) {
      window.clearInterval(this.musicTimer);
      this.musicTimer = null;
    }

    if (mode === 'idle') return;

    const tempoMs =
      mode === 'victory'
        ? 150
        : mode === 'storm'
        ? 380
        : Math.max(155, 255 - stageIndex * 14);

    this.musicTimer = window.setInterval(() => {
      this.playMusicStep();
    }, tempoMs);
  }

  private playMusicStep(): void {
    if (!this.ctx || !this.musicGain || this.muted || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;

    if (this.currentMode === 'victory') {
      // Joyful celebratory C64 jig for the archer's victory dance!
      const melody = [523.25, 659.25, 783.99, 1046.5, 783.99, 659.25, 587.33, 783.99, 659.25, 523.25, 440, 523.25, 659.25, 783.99, 880, 1046.5];
      const freq = melody[this.stepIndex % melody.length];
      this.playSidTone(freq, 'square', 0.12, 0.22, this.musicGain);
      if (this.stepIndex % 2 === 0) {
        this.playSidTone(freq * 0.25, 'triangle', 0.14, 0.28, this.musicGain);
      }
      this.stepIndex++;
      return;
    }

    if (this.currentMode === 'storm') {
      // Ominous low dread heartbeat during Demogorgon battle
      if (this.stepIndex % 4 === 0) {
        this.playSidTone(55, 'triangle', 0.34, 0.42, this.musicGain);
      } else if (this.stepIndex % 4 === 1) {
        this.playSidTone(51.91, 'sine', 0.28, 0.3, this.musicGain);
      }
      this.stepIndex++;
      return;
    }

    // Haunting Forbidden Forest C64 minor-mode ostinato (D harmonic minor / Phrygian tension)
    const bassLine = [73.42, 73.42, 87.31, 82.41, 73.42, 69.3, 65.41, 82.41];
    const eerieLead = [
      293.66, 0, 349.23, 311.13, 293.66, 0, 277.18, 220.0,
      293.66, 349.23, 440.0, 0, 415.3, 349.23, 311.13, 277.18,
    ];

    const step = this.stepIndex % 16;
    const bassFreq = bassLine[Math.floor(step / 2) % bassLine.length];
    if (step % 2 === 0) {
      const osc = this.ctx.createOscillator();
      const filt = this.ctx.createBiquadFilter();
      const g = this.ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(bassFreq, now);
      filt.type = 'lowpass';
      filt.frequency.setValueAtTime(340 + this.stageIntensity * 55, now);
      g.gain.setValueAtTime(0.28, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
      osc.connect(filt);
      filt.connect(g);
      g.connect(this.musicGain);
      osc.start(now);
      osc.stop(now + 0.24);
    }

    const leadFreq = eerieLead[step];
    if (leadFreq > 0) {
      const osc = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(leadFreq * (this.stageIntensity >= 4 ? 1.0 : 1.0), now);
      g.gain.setValueAtTime(0.16, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.connect(g);
      g.connect(this.musicGain);
      osc.start(now);
      osc.stop(now + 0.26);
    }

    this.stepIndex++;
  }

  private playSidTone(
    freq: number,
    type: OscillatorType,
    duration: number,
    volume: number,
    dest: AudioNode
  ): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    gain.gain.setValueAtTime(volume, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
    osc.connect(gain);
    gain.connect(dest);
    osc.start(now);
    osc.stop(now + duration + 0.02);
  }

  public playNock(): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const now = this.ctx.currentTime;
    // Bowstring draw creak
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(160, now);
    osc.frequency.exponentialRampToValueAtTime(310, now + 0.14);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
    osc.connect(gain);
    gain.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.17);
  }

  public playShoot(): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const now = this.ctx.currentTime;
    // Crisp bowstring twang
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.exponentialRampToValueAtTime(88, now + 0.14);
    g.gain.setValueAtTime(0.24, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.15);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.16);

    // Arrow air whistle
    if (this.noiseBuffer) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2600, now);
      bp.frequency.exponentialRampToValueAtTime(900, now + 0.16);
      bp.Q.value = 3;
      const ng = this.ctx.createGain();
      ng.gain.setValueAtTime(0.22, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      src.connect(bp);
      bp.connect(ng);
      ng.connect(this.sfxGain);
      src.start(now);
      src.stop(now + 0.19);
    }
  }

  public playFootstep(): void {
    if (!this.ctx || !this.sfxGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(420, now);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.11, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.065);
    src.connect(lp);
    lp.connect(g);
    g.connect(this.sfxGain);
    src.start(now);
    src.stop(now + 0.075);
  }

  public playHit(fatal: boolean): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = fatal ? 'sawtooth' : 'square';
    osc.frequency.setValueAtTime(fatal ? 420 : 280, now);
    osc.frequency.exponentialRampToValueAtTime(fatal ? 95 : 190, now + (fatal ? 0.24 : 0.1));
    g.gain.setValueAtTime(fatal ? 0.34 : 0.2, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + (fatal ? 0.26 : 0.12));
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.28);

    if (fatal) {
      // Crisp C64 starburst score chime
      this.playSidTone(880, 'triangle', 0.12, 0.18, this.sfxGain);
    }
  }

  public playMonsterCue(stageId: StageId): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const now = this.ctx.currentTime;

    if (stageId === 'wasps') {
      const osc = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(145, now);
      osc.frequency.linearRampToValueAtTime(195, now + 0.18);
      g.gain.setValueAtTime(0.09, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
      osc.connect(g);
      g.connect(this.sfxGain);
      osc.start(now);
      osc.stop(now + 0.24);
    } else if (stageId === 'frogs') {
      const osc = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(110, now);
      osc.frequency.exponentialRampToValueAtTime(64, now + 0.22);
      g.gain.setValueAtTime(0.14, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.connect(g);
      g.connect(this.sfxGain);
      osc.start(now);
      osc.stop(now + 0.25);
    } else if (stageId === 'wyrms') {
      if (!this.noiseBuffer) return;
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(520, now);
      bp.frequency.exponentialRampToValueAtTime(190, now + 0.45);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.28, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.48);
      src.connect(bp);
      bp.connect(g);
      g.connect(this.sfxGain);
      src.start(now);
      src.stop(now + 0.5);
    } else if (stageId === 'phantoms') {
      // Piercing C64 Phantom shriek!
      const osc = this.ctx.createOscillator();
      const lfo = this.ctx.createOscillator();
      const lfoGain = this.ctx.createGain();
      const g = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(980, now);
      osc.frequency.exponentialRampToValueAtTime(420, now + 0.55);
      lfo.frequency.value = 18;
      lfoGain.gain.value = 65;
      lfo.connect(lfoGain);
      lfoGain.connect(osc.frequency);
      g.gain.setValueAtTime(0.16, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.58);
      osc.connect(g);
      g.connect(this.sfxGain);
      osc.start(now);
      lfo.start(now);
      osc.stop(now + 0.6);
      lfo.stop(now + 0.6);
    } else if (stageId === 'snakes') {
      if (!this.noiseBuffer) return;
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const hp = this.ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.setValueAtTime(3200, now);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.18, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      src.connect(hp);
      hp.connect(g);
      g.connect(this.sfxGain);
      src.start(now);
      src.stop(now + 0.36);
    }
  }

  public playThunder(): void {
    if (!this.ctx || !this.sfxGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(2800, now);
    lp.frequency.exponentialRampToValueAtTime(110, now + 1.4);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.55, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 1.5);
    src.connect(lp);
    lp.connect(g);
    g.connect(this.sfxGain);
    src.start(now);
    src.stop(now + 1.55);
  }

  public playDeath(cause: DeathCause): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const now = this.ctx.currentTime;
    // Terrifying Paul Norman descending scream + gruesome impact
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = cause === 'snake' ? 'sawtooth' : 'square';
    osc.frequency.setValueAtTime(cause === 'out_of_arrows' ? 320 : 780, now);
    osc.frequency.exponentialRampToValueAtTime(92, now + 0.95);
    g.gain.setValueAtTime(0.32, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 1.0);
    osc.connect(g);
    g.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 1.05);

    if (this.noiseBuffer) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = cause === 'wyrm' ? 1400 : 720;
      const ng = this.ctx.createGain();
      ng.gain.setValueAtTime(0.3, now);
      ng.gain.exponentialRampToValueAtTime(0.001, now + 0.6);
      src.connect(lp);
      lp.connect(ng);
      ng.connect(this.sfxGain);
      src.start(now);
      src.stop(now + 0.65);
    }
  }

  public playStageClear(): void {
    if (!this.ctx || !this.sfxGain || this.muted) return;
    const notes = [392.0, 493.88, 587.33, 783.99];
    notes.forEach((n, i) => {
      window.setTimeout(() => {
        if (this.sfxGain) {
          this.playSidTone(n, 'triangle', 0.24, 0.28, this.sfxGain);
        }
      }, i * 115);
    });
  }

  public playFirework(): void {
    if (!this.ctx || !this.sfxGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1400, now);
    bp.frequency.exponentialRampToValueAtTime(300, now + 0.35);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.24, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.sfxGain);
    src.start(now);
    src.stop(now + 0.4);
  }

  public dispose(): void {
    if (this.musicTimer !== null) {
      window.clearInterval(this.musicTimer);
      this.musicTimer = null;
    }
    if (this.windNode) {
      try {
        this.windNode.stop();
      } catch {
        // already stopped
      }
      this.windNode = null;
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
