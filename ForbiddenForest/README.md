# Forbidden Forest — 3D WebGL Parallax Remake

A lifelike 3D WebGL (Three.js + React + TypeScript + Vite) browser recreation of Paul Norman's landmark 1983 Commodore 64 survival-horror action game **Forbidden Forest** (Cosmi).

## Features

- **Lifelike 3D Multi-Plane Parallax Forest**: Procedural PBR oak bark, mossy forest floor, instanced swaying grass, rolling hills, volumetric ground mist, glowing fireflies, and seamless wrapping across 5 forest glades featuring faithful 3D landmarks from the C64 original (moonlit pond, fallen hollow oak log, four-posted forest shrine, gnarled trees, and framing foreground trunks).
- **Dynamic Dusk-to-Storm Sky Cycle**: Smoothly progresses across all 7 trials from early dusk with a cratered full moon, to starry night, deep haunted night, pitch-black electrical thunderstorm with 3D jagged lightning flashes, and the bright cyan victory fireworks finale.
- **Faithful 1983 C64 Gameplay**:
  - Four difficulty tiers: **INNOCENT [F1]**, **TROOPER [F3]**, **DAREDEVIL [F5]**, and **CRAZY [F7]**.
  - Authentic plant-and-aim bow tension (press Fire once to nock, press again to fire; hold Left/Right to sprint away and clear non-frog threats), plus an optional **Point & Shoot** toggle for direct mouse aiming.
  - All 7 chronological trials: **Giant Spiders → Killer Wasps → Giant Frogs → Winged Wyrms (headshot-only kills!) → Phantoms & Skeletons → Giant Cobras (alternating venom spit & golden skeletal dissolve death!) → The Demogorgon** (revealed only by lightning!).
  - Reserve quivers (4 flanking icons + physical 3D foreground quivers), unused arrow bonuses (+100 pts/arrow), stage-clear victory bounce, and persisted `HISCORE`.
- **Procedural Web Audio Engine**: C64 SID-inspired eerie minor-key forest music and foley SFX (bowstring draw/twang, footsteps, creature cues, thunderclaps, death screams, victory jig).

## Running Locally

```bash
npm install
npm run dev
```

## Production Build

```bash
npm run build
npm run preview
```
