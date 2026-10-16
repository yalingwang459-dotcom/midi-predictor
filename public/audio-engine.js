import { performanceNotes, roomImpulse } from "./performance.js";
import { SampleBank } from "./sample-bank.js";
import { audibleTracks } from "./project.js";
export class AudioEngine {
  constructor(onFrame) {
    this.onFrame = onFrame;
    this.voices = [];
    this.running = false;
    this.expressive = true;
    this.room = true;
    this.samples = new Map();
    this.bank = new SampleBank();
    this.instrumentSamples = new Map();
  }
  async ready() {
    if (!this.context) {
      this.context = new AudioContext();
      this.master = this.context.createGain();
      this.master.gain.value = 0.65;
      const compressor = this.context.createDynamicsCompressor();
      // Avoid the Web Audio defaults (-24dB / 12:1), which flatten soft phrases.
      compressor.threshold.value = -12;
      compressor.knee.value = 10;
      compressor.ratio.value = 3;
      compressor.attack.value = 0.01;
      compressor.release.value = 0.2;
      this.master.connect(compressor).connect(this.context.destination);
      this.roomInput = this.context.createGain();
      this.roomInput.gain.value = this.room ? 0.12 : 0;
      const convolver = this.context.createConvolver();
      convolver.buffer = roomImpulse(this.context);
      this.roomOutput = this.context.createGain();
      this.roomInput.connect(convolver).connect(this.roomOutput).connect(this.master);
    }
    await this.context.resume();
  }
  setPerformance(expressive, room) {
    this.expressive = expressive;
    this.room = room;
    if (this.roomInput) this.roomInput.gain.setTargetAtTime(room ? 0.12 : 0, this.context.currentTime, 0.03);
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
    if (this.roomOutput) this.roomOutput.gain.value = 0;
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

  async play(project, { from = 0, loop = false, to = null } = {}) {
    this.stop();
    const sequence = this.sequence;
    await this.ready();
    await this.prepare(project.tracks);
    if (sequence !== this.sequence) return;
    this.project = structuredClone(project);
    this.startBeat = from;
    this.loopStart = from;
    this.toBeat = to;
    this.loop = loop;
    this.running = true;
    this.schedule();
  }
  async prepare(tracks) {
    await Promise.all(
      [
        ...new Set(
          tracks
            .filter((t) => t.notes.length && !this.samples.has(t.id))
            .map((t) => t.instrument),
        ),
      ].map(async (instrument) => {
        const buffers = await this.bank.load(this.context, instrument);
        if (buffers) this.instrumentSamples.set(instrument, buffers);
      }),
    );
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
    if (this.toBeat !== null)
      this.endBeat = Math.min(this.endBeat, this.toBeat);
    this.origin = ctx.currentTime + 0.08;
    if (this.roomOutput) this.roomOutput.gain.value = 1;
    this.mixes = new Map();
    const audible = new Set(audibleTracks(p.tracks).map((t) => t.id));
    for (const t of p.tracks) {
      const gain = ctx.createGain(),
        pan = ctx.createStereoPanner();
      gain.gain.value = audible.has(t.id) ? t.volume : 0;
      pan.pan.value = t.pan;
      gain.connect(pan).connect(this.master);
      if (t.instrument === "piano" && this.roomInput) pan.connect(this.roomInput);
      this.mixes.set(t.id, { gain, pan });
      for (const n of performanceNotes(t, p, this.expressive)) {
        if (
          n.start_beat + n.duration_beats <= this.startBeat ||
          n.start_beat >= this.endBeat
        )
          continue;
        const start =
            this.origin +
            Math.max(0, n.start_beat - this.startBeat) * beatSeconds,
          dur =
            (Math.min(this.endBeat, n.start_beat + n.duration_beats) -
              Math.max(this.startBeat, n.start_beat)) *
            beatSeconds;
        this.note(n, t.instrument, start, dur, gain, t.id);
      }
    }
    const tick = () => {
      if (!this.running) return;
      const beat =
        this.startBeat +
        Math.max(0, ctx.currentTime - this.origin) / beatSeconds;
      this.onFrame?.(Math.min(beat, this.endBeat), true);
      if (beat >= this.endBeat + (this.loop ? 0 : (this.room ? 2.25 : 1.05) / beatSeconds)) {
        if (this.loop) {
          this.releaseMixes();
          this.voices = [];
          this.startBeat = this.loopStart;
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
  async loadSample(id, bytes, root) {
    if (!Number.isInteger(root) || root < 0 || root > 127)
      throw Error("采样原音高须为0–127");
    await this.ready();
    const buffer = await this.context.decodeAudioData(bytes.slice(0));
    if (buffer.duration < 0.05 || buffer.duration > 30)
      throw Error("单音采样长度需为0.05–30秒");
    this.samples.delete(id);
    this.samples.set(id, { buffer, root });
    while (this.samples.size > 16)
      this.samples.delete(this.samples.keys().next().value);
  }
  setSampleRoot(id, root) {
    if (!Number.isInteger(root) || root < 0 || root > 127)
      throw Error("采样原音高须为0–127");
    const sample = this.samples.get(id);
    if (sample) sample.root = root;
  }
  clearSample(id) {
    this.samples.delete(id);
  }
  async audition(track, note, tempo) {
    this.stop();
    const sequence = this.sequence;
    await this.ready();
    await this.prepare([{ ...track, notes: [note] }]);
    if (sequence !== this.sequence) return;
    const gain = this.context.createGain(),
      pan = this.context.createStereoPanner();
    gain.gain.value = track.volume;
    pan.pan.value = track.pan;
    gain.connect(pan).connect(this.master);
    this.note(
      note,
      track.instrument,
      this.context.currentTime + 0.02,
      Math.min(2, (note.duration_beats * 60) / tempo),
      gain,
      track.id,
    );
    setTimeout(() => {
      gain.disconnect();
      pan.disconnect();
    }, 3200);
  }
  note(n, instrument, at, duration, destination, trackId) {
    const ctx = this.context,
      env = ctx.createGain();
    const sample =
      this.samples.get(trackId) ||
      this.bank.closest(this.instrumentSamples.get(instrument), n.pitch);
    if (sample) {
      env.connect(destination);
      const grandPiano = instrument === "piano" && !this.samples.has(trackId);
      const source = ctx.createBufferSource();
      source.buffer = sample.buffer;
      source.playbackRate.value = 2 ** ((n.pitch - sample.root) / 12);
      const available = source.buffer.duration / source.playbackRate.value;
      const sustain =
        !this.samples.has(trackId) &&
        ["strings", "pad", "flute", "synth"].includes(instrument) &&
        source.buffer.duration > 0.3;
      if (sustain) {
        source.loop = true;
        source.loopStart = source.buffer.duration * 0.35;
        source.loopEnd = source.buffer.duration * 0.85;
      }
      const hold = Math.max(
          0.0001,
          sustain ? duration : Math.min(duration, available * 0.9),
        ),
        end = sustain
          ? hold + 0.15
          : Math.min(available, hold + (grandPiano ? 1 : 0.08));
      const level = Math.max(
        0.001,
        (grandPiano ? (n.velocity / 127) ** 1.4 : n.velocity / 127) * 0.6,
      );
      env.gain.setValueAtTime(0.0001, at);
      env.gain.exponentialRampToValueAtTime(
        level,
        at + Math.min(0.005, hold / 3),
      );
      env.gain.setValueAtTime(level, at + hold);
      // Preserve the recording's decay; a damper release replaces the old 80ms cut.
      if (grandPiano) env.gain.setTargetAtTime(0.0001, at + hold, 0.14);
      else env.gain.exponentialRampToValueAtTime(0.0001, at + end);
      let tone;
      if (grandPiano) {
        // One recorded layer: soft-strike filtering approximates darker dynamics.
        tone = ctx.createBiquadFilter();
        tone.type = "lowpass";
        tone.frequency.value = 2200 + 11000 * (n.velocity / 127) ** 1.5;
        tone.Q.value = 0.5;
        source.connect(tone).connect(env);
      } else source.connect(env);
      source.start(at);
      source.stop(at + end);
      this.voices.push(source);
      source.onended = () => {
        source.disconnect();
        tone?.disconnect();
        env.disconnect();
        this.voices = this.voices.filter((v) => v !== source);
      };
      return;
    }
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
