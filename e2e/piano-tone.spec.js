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

test('piano test bypasses generation, leaves the score intact, and exposes performance comparison', async ({ page }) => {
  let generated = 0;
  page.on('request', req => { if (req.url().includes('/api/local/arrange')) generated++; });
  await page.goto('/');
  const before = await page.evaluate(() => localStorage.getItem('midi-studio-project-v1'));
  await page.locator('#performanceMode').selectOption('score');
  await page.locator('#pianoRoom').uncheck();
  await page.locator('#pianoTest').click();
  await expect(page.locator('#pianoSource')).toContainText('已加载：Salamander');
  await expect(page.locator('#pianoSource')).toContainText('干声');
  expect(await page.evaluate(() => localStorage.getItem('midi-studio-project-v1'))).toBe(before);
  expect(generated).toBe(0);
  await page.locator('#stop').click();
  await page.locator('#performanceMode').selectOption('phrase');
  await page.locator('#pianoRoom').check();
  await page.locator('#pianoTest').click();
  await expect(page.locator('#pianoSource')).toContainText('小厅空间');
  await page.locator('#stop').click();
});

test('small-room rendering has a stereo decay and no permanent noise floor', async ({ page }) => {
  await page.goto('/');
  const rendered = await page.evaluate(async () => {
    const { roomImpulse } = await import('/performance.js');
    const context = new OfflineAudioContext(2, 44100 * 3, 44100);
    const impulse = context.createBufferSource();
    const click = context.createBuffer(1, 1, 44100);
    click.getChannelData(0)[0] = 1;
    impulse.buffer = click;
    const convolver = context.createConvolver();
    convolver.buffer = roomImpulse(context);
    impulse.connect(convolver).connect(context.destination);
    impulse.start(0);
    const out = await context.startRendering();
    const energy = (channel, start, end) => out.getChannelData(channel).slice(start*44100, end*44100).reduce((s,x) => s+x*x,0);
    return { early: energy(0,0.02,0.2), tail: energy(0,0.3,0.5), silence: energy(0,1.5,2.5), diff: out.getChannelData(0).some((v,i) => Math.abs(v-out.getChannelData(1)[i]) > 1e-6) };
  });
  expect(rendered.early).toBeGreaterThan(rendered.tail);
  expect(rendered.tail).toBeGreaterThan(0);
  expect(rendered.silence).toBeLessThan(1e-12);
  expect(rendered.diff).toBe(true);
});
