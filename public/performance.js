// Playback phrasing only. No random timing, reharmonization or score mutations.
export function performanceNotes(track, project, expressive = true) {
  const notes = track.notes.map(n => ({ ...n }));
  if (!expressive || track.instrument === 'drums' || !notes.length) return notes;
  const ordered = [...notes].sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch);
  const bar = project.numerator * 4 / project.denominator;
  const groups = [];
  for (const note of ordered) {
    const group = groups.at(-1);
    if (group && Math.abs(group.start - note.start_beat) < 1e-6) group.notes.push(note);
    else groups.push({ start: note.start_beat, notes: [note] });
  }
  const velocities = notes.map(n => n.velocity);
  // Keep intentionally authored dynamics; supply a modest contour only to flat input.
  const flat = Math.max(...velocities) - Math.min(...velocities) < 8;
  let phrase = [];
  const finish = () => {
    const start = phrase[0]?.start, end = phrase.at(-1)?.start;
    for (const group of phrase) {
      const position = end > start ? (group.start - start) / (end - start) : 0.5;
      const contour = 0.9 + 0.16 * Math.sin(Math.PI * position);
      const metric = Math.abs(group.start / bar - Math.round(group.start / bar)) < 1e-6 ? 1.025 : 1;
      const top = Math.max(...group.notes.map(n => n.pitch));
      for (const note of group.notes) {
        const voicing = track.instrument === 'piano' && group.notes.length > 1 && note.pitch !== top ? 0.88 : 1;
        note.velocity = Math.max(1, Math.min(127, Math.round(note.velocity * (flat ? contour * metric : 1) * voicing)));
      }
    }
    phrase = [];
  };
  for (let i = 0; i < groups.length; i++) {
    const group = groups[i], previous = groups[i-1];
    const previousEnd = previous && Math.max(...previous.notes.map(n => n.start_beat + n.duration_beats));
    if (phrase.length && (group.start - previousEnd >= 0.4 || group.start - phrase[0].start >= bar * 2)) finish();
    phrase.push(group);
  }
  if (phrase.length) finish();
  return notes;
}

export function roomImpulse(context) {
  const length = Math.ceil(context.sampleRate * 1.2);
  const buffer = context.createBuffer(2, length, context.sampleRate);
  for (let channel = 0; channel < 2; channel++) {
    const data = buffer.getChannelData(channel);
    let state = 1741 + channel * 399;
    for (let i = Math.floor(context.sampleRate * 0.015); i < length; i++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      data[i] = (state / 2147483648 - 1) * Math.exp(-7 * i / length);
    }
  }
  return buffer;
}
