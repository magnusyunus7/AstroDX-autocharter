"""Keep BREAK accents supported by attacks in the source audio."""

from dataclasses import replace

import numpy as np

from astrodx.chart.ir import ChartData, Slide
from astrodx.chart.maidata import TimedChart


def _local_peak(frames, signal, seconds):
    left = np.searchsorted(frames, seconds - 0.035, side="left")
    right = np.searchsorted(frames, seconds + 0.035, side="right")
    return float(signal[left:right].max(initial=0))


class BreakAccents:
    def __init__(self, frames, onset, log_mel):
        self.frames = frames
        low = log_mel[:, :7]
        self.bass = np.maximum(0, np.diff(low, axis=0, prepend=low[:1])).mean(axis=1)
        self.onset = onset
        self.bass_floor = max(1e-6, float(np.quantile(self.bass, 0.80)))
        self.onset_floor = max(1e-6, float(np.quantile(onset, 0.85)))
        self.strong_onset = max(1e-6, float(np.quantile(onset, 0.96)))

    def supports(self, seconds):
        onset = _local_peak(self.frames, self.onset, seconds)
        bass = _local_peak(self.frames, self.bass, seconds)
        return onset > self.strong_onset or (onset >= self.onset_floor and bass >= self.bass_floor)

    def supports_repeat(self, seconds):
        """A repeated lane should sit on a distinct attack in the local phrase."""
        left, right = np.searchsorted(self.frames, [seconds - 0.12, seconds + 0.12])
        local = self.frames[left:right]
        surroundings = self.onset[left:right][np.abs(local - seconds) >= 0.05]
        peak = _local_peak(self.frames, self.onset, seconds)
        return (len(surroundings) > 0 and self.supports(seconds)
                and peak > 1.45 * float(np.quantile(surroundings, 0.65)))

    def filter(self, timed):
        notes = []
        removed = 0
        for note in timed.chart.notes:
            start = timed.audio_seconds(note.beat)
            if note.brk and not self.supports(start):
                note = replace(note, brk=False)
                removed += 1
            if isinstance(note, Slide) and note.paths[0].brk:
                path = note.paths[0]
                length = path.wait + path.travel_beats
                landing = start + float(length) * 60 / timed.chart.bpm_at(note.beat)
                if not self.supports(landing):
                    note = replace(note, paths=(replace(path, brk=False),))
                    removed += 1
            notes.append(note)
        return TimedChart(ChartData(timed.chart.tempo, notes).canonical(), timed.first, timed.issues), removed
