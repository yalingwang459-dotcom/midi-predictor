import { test } from 'node:test';
import assert from 'node:assert/strict';
import { performanceNotes } from '../public/performance.js';
const project = { numerator: 4, denominator: 4 };
const make = () => ({ instrument: 'piano', role: 'melody', notes: Array.from({ length: 8 }, (_, i) => ({ pitch: 60+i, start_beat: i*0.5, duration_beats: 0.5, velocity: 80 })) });
test('phrasing changes flat dynamics reproducibly without changing pitch, time or source score', () => {
  const track = make(), original = structuredClone(track);
  const played = performanceNotes(track, project);
  assert.deepEqual(track, original);
  assert.deepEqual(performanceNotes(track, project, false), original.notes);
  assert.deepEqual(played, performanceNotes(track, project));
  assert.ok(new Set(played.map(n => n.velocity)).size > 3);
  assert.ok(played[3].velocity > played[0].velocity);
  assert.ok(played[3].velocity > played.at(-1).velocity);
  assert.deepEqual(played.map(({velocity, ...n}) => n), original.notes.map(({velocity, ...n}) => n));
});
test('authored dynamics and drum groove are preserved, piano inner voices sit below the top', () => {
  const track = make(); track.notes.forEach((n, i) => n.velocity = 40+i*10);
  assert.deepEqual(performanceNotes(track, project), track.notes);
  const drum = { ...make(), instrument: 'drums' };
  assert.deepEqual(performanceNotes(drum, project), drum.notes);
  const chord = { instrument: 'piano', notes: [60,64,67].map(pitch => ({pitch, start_beat:0, duration_beats:1, velocity:80})) };
  const played = performanceNotes(chord, project);
  assert.ok(played[0].velocity < played[2].velocity);
  assert.equal(played[0].velocity, played[1].velocity);
});
