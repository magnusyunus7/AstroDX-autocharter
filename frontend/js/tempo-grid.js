// Project a tempo map onto the audio clock while preserving the chart beat count.
const EPSILON = 1e-8;

export function beatNumber(value) {
  const [numerator, denominator = 1] = String(value).split("/");
  return Number(numerator) / Number(denominator);
}

export function tempoGrid(bpm, first, tempoMap, beatsPerBar = 4) {
  const points = tempoMap ?? [{ beat: "0", bpm }];
  const segments = [];
  for (const point of points) {
    const beat = beatNumber(point.beat);
    const previous = segments.at(-1);
    const time = previous ? previous.time + (beat - previous.beat) * previous.period : first;
    segments.push({ beat, time, bpm: point.bpm, period: 60 / point.bpm });
  }
  return {
    key: JSON.stringify([first, points]),
    markers: segments.slice(1),
    position(seconds) {
      let segment = segments[0];
      for (const next of segments.slice(1)) {
        if (next.time > seconds + EPSILON) break;
        segment = next;
      }
      return { beat: segment.beat + (seconds - segment.time) / segment.period, bpm: segment.bpm };
    },
    *lines(from, to, pixelsPerSecond = 0) {
      for (let i = 0; i < segments.length; i++) {
        const segment = segments[i], next = segments[i + 1];
        const end = next?.time ?? Infinity;
        if (end < from - EPSILON) continue;
        if (segment.time > to + EPSILON && (tempoMap || i > 0)) break;
        const start = i === 0 && !tempoMap ? from : Math.max(from, segment.time);
        const pxBeat = segment.period * pixelsPerSecond;
        const sub = pxBeat > 90 ? 4 : pxBeat > 40 ? 2 : 1;
        let k = Math.ceil((segment.beat + (start - segment.time) / segment.period) * sub - EPSILON);
        for (;; k++) {
          const beat = k / sub;
          const time = segment.time + (beat - segment.beat) * segment.period;
          if (time > to + EPSILON || time >= end - EPSILON) break;
          const isBeat = k % sub === 0;
          yield { time, beat, isBeat, isBar: isBeat && beat % beatsPerBar === 0, pxBeat };
        }
      }
    },
  };
}
