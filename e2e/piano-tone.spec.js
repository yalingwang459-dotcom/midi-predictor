import { test, expect } from '@playwright/test';

test('grand piano decodes, responds to velocity, and keeps a bounded release tail', async ({ page }) => {
  await page.goto('/');
  const result = await page.evaluate(async () => {
    const { SampleBank } = await import('/sample-bank.js');
    const { AudioEngine } = await import('/audio-engine.js');
    const context = new AudioContext();
    const samples = await new SampleBank().load(context, 'piano');
    const center = samples.find(s => s.root === 60);
    const render = async velocity => {
      const offline = new OfflineAudioContext(2, 44100 * 2, 44100);
      const engine = new AudioEngine();
      engine.context = offline;
      engine.instrumentSamples.set('piano', samples);
      engine.note({ pitch: 60, velocity }, 'piano', 0, 0.3, offline.destination, 'piano');
      const buffer = await offline.startRendering();
      const data = buffer.getChannelData(0);
      const rms = (a, b) => Math.sqrt(data.slice(a * 44100, b * 44100).reduce((s, x) => s + x*x, 0) / ((b-a)*44100));
      return { attack: rms(0.03, 0.25), release: rms(0.45, 0.6), end: rms(1.5, 1.8), peak: Math.max(...data.map(Math.abs)) };
    };
    const soft = await render(40), loud = await render(110);
    await context.close();
    return { channels: center.buffer.numberOfChannels, duration: center.buffer.duration, soft, loud };
  });
  expect(result.channels).toBe(2);
  expect(result.duration).toBeGreaterThan(3);
  expect(result.loud.attack).toBeGreaterThan(result.soft.attack * 2);
  expect(result.loud.release).toBeGreaterThan(0.0001);
  expect(result.loud.release).toBeLessThan(result.loud.attack);
  expect(result.loud.end).toBeLessThan(0.000001);
  expect(result.loud.peak).toBeLessThan(1);
});
