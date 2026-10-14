import { audibleTracks } from "./project.js";
export class AudioEngine {
  constructor(onFrame) {
    this.onFrame = onFrame;
    this.voices = [];
    this.running = false;
  }
  async ready() {
    if (!this.context) {
      this.context = new AudioContext();
      this.master = this.context.createGain();
      this.master.gain.value = 0.65;
      const compressor = this.context.createDynamicsCompressor();
      this.master.connect(compressor).connect(this.context.destination);
    }
    await this.context.resume();
  }
  stop() {
    this.sequence = (this.sequence || 0) + 1;
    this.running = false;
    cancelAnimationFrame(this.frame);
    for (const v of this.voices)
      try {
        v.stop();
      } catch {}
    this.voices = [];
    this.releaseMixes();
    this.onFrame?.(this.startBeat || 0, false);
  }
  setMix(project) {
    if (!this.context) return;
    this.project = structuredClone(project);
    const audible = new Set(audibleTracks(project.tracks).map((t) => t.id));
    for (const track of project.tracks) {
      const mix = this.mixes?.get(track.id);
      if (mix) {
        mix.gain.gain.setTargetAtTime(
          audible.has(track.id) ? track.volume : 0,
          this.context.currentTime,
          0.02,
        );
        mix.pan.pan.value = track.pan;
      }
    }
  }

  async play(project, { from = 0, loop = false } = {}) {
    this.stop();
    const sequence = this.sequence;
    await this.ready();
    if (sequence !== this.sequence) return;
    this.project = structuredClone(project);
    this.startBeat = from;
    this.loop = loop;
    this.running = true;
    this.schedule();
  }
  schedule() {
    const p = this.project,
      ctx = this.context,
      beatSeconds = 60 / p.tempo;
    this.endBeat = Math.max(
      (p.bars * p.numerator * 4) / p.denominator,
      ...p.tracks.flatMap((t) =>
        t.notes.map((n) => n.start_beat + n.duration_beats),
      ),
    );
    this.origin = ctx.currentTime + 0.08;
    this.mixes = new Map();
    const audible = new Set(audibleTracks(p.tracks).map((t) => t.id));
    for (const t of p.tracks) {
      const gain = ctx.createGain(),
        pan = ctx.createStereoPanner();
      gain.gain.value = audible.has(t.id) ? t.volume : 0;
      pan.pan.value = t.pan;
      gain.connect(pan).connect(this.master);
      this.mixes.set(t.id, { gain, pan });
      for (const n of t.notes) {
        if (n.start_beat + n.duration_beats <= this.startBeat) continue;
        const start =
            this.origin +
            Math.max(0, n.start_beat - this.startBeat) * beatSeconds,
          dur =
            (n.start_beat +
              n.duration_beats -
              Math.max(this.startBeat, n.start_beat)) *
            beatSeconds;
        this.note(n, t.instrument, start, dur, gain);
      }
    }
    const tick = () => {
      if (!this.running) return;
      const beat =
        this.startBeat +
        Math.max(0, ctx.currentTime - this.origin) / beatSeconds;
      this.onFrame?.(Math.min(beat, this.endBeat), true);
      if (beat >= this.endBeat + 0.25) {
        if (this.loop) {
          this.releaseMixes();
          this.voices = [];
          this.startBeat = 0;
          this.schedule();
          return;
        }
        this.stop();
        this.releaseMixes();
        return;
      }
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }
  releaseMixes() {
    for (const { gain, pan } of this.mixes?.values() || []) {
      gain.disconnect();
      pan.disconnect();
    }
    this.mixes?.clear();
  }
  note(n, instrument, at, duration, destination) {
    const ctx = this.context,
      env = ctx.createGain();
    const amplitude = (n.velocity / 127) * 0.22;
    env.connect(destination);
    if (instrument === "drums") {
      const length = n.pitch === 42 ? 0.09 : 0.24;
      env.gain.setValueAtTime(amplitude, at);
      env.gain.exponentialRampToValueAtTime(0.0001, at + length);
      if (n.pitch === 36) {
        const osc = ctx.createOscillator();
        osc.frequency.setValueAtTime(130, at);
        osc.frequency.exponentialRampToValueAtTime(45, at + 0.12);
        osc.connect(env);
        osc.start(at);
        osc.stop(at + length);
        this.voices.push(osc);
        osc.onended = () => {
          osc.disconnect();
          env.disconnect();
        };
      } else {
        const data = ctx.createBuffer(
            1,
            Math.ceil(ctx.sampleRate * length),
            ctx.sampleRate,
          ),
          array = data.getChannelData(0);
        for (let i = 0; i < array.length; i++) array[i] = Math.random() * 2 - 1;
        const noise = ctx.createBufferSource(),
          filter = ctx.createBiquadFilter();
        noise.buffer = data;
        filter.type = n.pitch === 42 ? "highpass" : "bandpass";
        filter.frequency.value = n.pitch === 42 ? 7000 : 1800;
        noise.connect(filter).connect(env);
        noise.start(at);
        noise.stop(at + length);
        this.voices.push(noise);
        noise.onended = () => {
          noise.disconnect();
          filter.disconnect();
          env.disconnect();
        };
      }
      return;
    }
    const attack = instrument === "strings" ? 0.08 : 0.008,
      release = instrument === "strings" ? 0.3 : 0.15;
    const freq = 440 * 2 ** ((n.pitch - 69) / 12);
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value =
      instrument === "bass" ? 1000 : instrument === "strings" ? 2600 : 4500;
    filter.connect(env);
    env.gain.setValueAtTime(0.0001, at);
    env.gain.exponentialRampToValueAtTime(
      amplitude,
      at + Math.min(attack, duration / 3),
    );
    env.gain.exponentialRampToValueAtTime(
      amplitude * (instrument === "strings" ? 0.75 : 0.22),
      at + duration,
    );
    env.gain.exponentialRampToValueAtTime(0.0001, at + duration + release);
    const overtones =
      instrument === "piano"
        ? [1, 0.25, 0.1]
        : instrument === "epiano"
          ? [1, 0.35, 0.05]
          : [1, 0.1];
    let pending = overtones.length;
    overtones.forEach((weight, i) => {
      const osc = ctx.createOscillator(),
        g = ctx.createGain();
      g.gain.value = weight;
      osc.type = instrument === "strings" ? "sawtooth" : "sine";
      osc.frequency.value = freq * (i + 1);
      osc.connect(g).connect(filter);
      osc.start(at);
      osc.stop(at + duration + release + 0.01);
      this.voices.push(osc);
      osc.onended = () => {
        osc.disconnect();
        g.disconnect();
        this.voices = this.voices.filter((v) => v !== osc);
        if (--pending === 0) {
          filter.disconnect();
          env.disconnect();
        }
      };
    });
  }
}
