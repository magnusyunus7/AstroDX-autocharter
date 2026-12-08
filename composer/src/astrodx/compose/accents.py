"""Relate authored chart gestures to attacks and energy in the audio."""

from bisect import bisect_right
from dataclasses import replace
from fractions import Fraction
from functools import cached_property

import numpy as np

from astrodx.chart.ir import ChartData, Slide
from astrodx.chart.maidata import TimedChart
from astrodx.when.density import _moving_mean

ATTACK_SAMPLE_SECONDS = 0.12
BREAK_PEAK_ALIGNMENT_SECONDS = 0.020


def _local_peak(frames, signal, seconds):
    left = np.searchsorted(frames, seconds - 0.035, side="left")
    right = np.searchsorted(frames, seconds + 0.035, side="right")
    return float(signal[left:right].max(initial=0))


class SlideAccents:
    def __init__(self, frames, onset, rms, tempo):
        self.frames = frames
        self.onset = onset
        self.rms = rms
        self.tempo_beats = [float(beat) for beat, _ in tempo]
        self.tempo_bpms = [bpm for _, bpm in tempo]
        self.onset_reference = max(1e-6, float(np.quantile(onset, 0.8)))
        self.energy_reference = max(1e-6, float(np.quantile(rms, 0.75)))

    def paired_slide_starts(self, timing, last_beat, cutoff, protected, doubled=frozenset()):
        """Find adjacent triplet calls with a stronger answering subdivision."""
        attacks = {}
        steps = {}
        for tick in range(int(last_beat)):
            beat = Fraction(tick)
            bpm = timing.chart.bpm_at(beat)
            step = 2 if tick in doubled else 1
            cell = 2 * step
            if not 50 <= bpm / step <= 65 or any(beat < mark < beat + cell for mark, _ in timing.chart.tempo):
                continue
            start = timing.audio_seconds(beat)
            end = timing.audio_seconds(beat + cell)
            if start < 0 or end > cutoff or any(left < end and start < right for left, right in protected):
                continue
            head = [_local_peak(self.frames, self.onset, timing.audio_seconds(beat + Fraction(i * step, 3)))
                    / self.onset_reference for i in range(3)]
            reply = _local_peak(self.frames, self.onset, timing.audio_seconds(beat + Fraction(4 * step, 3)))
            reply /= self.onset_reference
            if min(head) >= 0.85 and reply >= max(head[1] + 0.30, head[1] * 1.27):
                attacks[beat] = reply - head[1]
                steps[beat] = step
        candidates = []
        for beat, step in steps.items():
            cell = 2 * step
            if (steps.get(beat + cell) == step
                    and (steps.get(beat - cell) == step or steps.get(beat + 2 * cell) == step)
                    and not any(beat < mark < beat + 2 * cell for mark, _ in timing.chart.tempo)):
                candidates.append((-(attacks[beat] + attacks[beat + cell]), beat, step))
        return {beat: step for _, beat, step in sorted(candidates)}

    def landing_strength(self, beat, seconds, wait_beats, travel_beats):
        bpm = self.tempo_bpms[max(0, bisect_right(self.tempo_beats, beat) - 1)]
        end = seconds + (wait_beats + travel_beats) * 60 / bpm
        return _local_peak(self.frames, self.onset, end) / self.onset_reference

    def hold_score(self, beat, seconds, length):
        """Prefer an audible attack with sound that persists through the hold."""
        attack = _local_peak(self.frames, self.onset, seconds) / self.onset_reference
        if attack <= 0.65:
            return 0.0
        bpm = self.tempo_bpms[max(0, bisect_right(self.tempo_beats, beat) - 1)]
        end = seconds + length * 60 / bpm
        if end > self.frames[-1] or end - seconds < 0.16:
            return 0.0
        left, right = np.searchsorted(self.frames, [seconds + 0.04, end])
        if right - left < 2:
            return 0.0
        sustain = float(np.quantile(self.rms[left:right], 0.25)) / self.energy_reference
        return min(1.0, (attack - 0.65) / 0.75) * min(1.0, max(0.0, sustain - 0.45) / 0.4)

    def score(self, beat, seconds, wait_beats, travel_beats):
        """Favor audible launches and bodies, with extra support for an accented landing."""
        attack = _local_peak(self.frames, self.onset, seconds) / self.onset_reference
        if attack <= 1.0:
            return 0.0
        bpm = self.tempo_bpms[max(0, bisect_right(self.tempo_beats, beat) - 1)]
        start = seconds + wait_beats * 60 / bpm
        end = start + travel_beats * 60 / bpm
        if end > self.frames[-1]:
            return 0.0
        left, right = np.searchsorted(self.frames, [start, end])
        if right - left < 2:
            return 0.0
        sustain = float(np.quantile(self.rms[left:right], 0.25)) / self.energy_reference
        if sustain <= 0.45:
            return 0.0
        support = min(1.0, (attack - 1.0) / 1.3) * min(1.0, (sustain - 0.45) / 0.35)
        landing = _local_peak(self.frames, self.onset, end) / self.onset_reference
        landing_support = min(1.0, max(0.0, (landing - 1.25) / 1.25))
        return min(1.0, support * (1 + 0.30 * landing_support))


class BreakAccents:
    def __init__(self, frames, onset, log_mel):
        self.frames = frames
        self.log_mel = log_mel
        low = log_mel[:, :7]
        self.bass = np.maximum(0, np.diff(low, axis=0, prepend=low[:1])).mean(axis=1)
        self.onset = onset
        self.bass_floor = max(1e-6, float(np.quantile(self.bass, 0.80)))
        self.repeat_onset_floor = max(1e-6, 0.90 * float(np.quantile(onset, 0.80)))
        self.onset_floor = max(1e-6, float(np.quantile(onset, 0.85)))
        self.strong_onset = max(1e-6, float(np.quantile(onset, 0.96)))

    def supports(self, seconds):
        onset = _local_peak(self.frames, self.onset, seconds)
        bass = _local_peak(self.frames, self.bass, seconds)
        return onset > self.strong_onset or (onset >= self.onset_floor and bass >= self.bass_floor)

    @cached_property
    def _driving_passages(self):
        samples = np.arange(0.0, self.frames[-1], ATTACK_SAMPLE_SECONDS)
        detected = np.fromiter((self.supports(time) for time in samples), dtype=float, count=len(samples))
        return _moving_mean(detected, 12) >= 0.65

    def driving(self, seconds):
        """Detect sustained rhythmic attacks around a chart moment."""
        if not len(self._driving_passages):
            return False
        index = min(len(self._driving_passages) - 1, max(0, round(seconds / ATTACK_SAMPLE_SECONDS)))
        return bool(self._driving_passages[index])

    def supports_repeat(self, seconds):
        """A repeated lane should sit on a distinct attack in the local phrase."""
        peak = _local_peak(self.frames, self.onset, seconds)
        if not self.supports(seconds) or not self._stands_out(seconds, peak):
            return False
        # Compare attacks beyond the immediate hit so regular kicks at the
        # same strength do not all favor a return to the previous pad.
        surrounding = [_local_peak(self.frames, self.onset, seconds + shift)
                       for shift in (-0.32, -0.24, -0.16, -0.08, 0.08, 0.16, 0.24, 0.32)]
        return peak > 1.10 * float(np.quantile(surrounding, 0.75))

    def supports_repeat_pair(self, previous, current):
        """Keep a quick same-pad return when two distinct attacks share a sound."""
        if current - previous < 0.075 or len(self.frames) < 6:
            return False
        if min(_local_peak(self.frames, self.onset, time)
               for time in (previous, current)) < self.repeat_onset_floor:
            return False
        attacks = []
        for seconds in (previous, current):
            index = int(np.clip(np.searchsorted(self.frames, seconds), 2, len(self.frames) - 4))
            attacks.append(np.maximum(0, self.log_mel[index:index + 4].max(axis=0) - self.log_mel[index - 2]))
        first, second = attacks
        scale = float(np.linalg.norm(first) * np.linalg.norm(second))
        return scale > 1e-6 and float(np.dot(first, second)) / scale >= 0.58

    def _stands_out(self, seconds, peak):
        left, right = np.searchsorted(self.frames, [seconds - 0.12, seconds + 0.12])
        local = self.frames[left:right]
        surroundings = self.onset[left:right][np.abs(local - seconds) >= 0.05]
        return len(surroundings) > 0 and peak > 1.45 * float(np.quantile(surroundings, 0.65))

    def supports_break(self, seconds):
        """A BREAK follows a shared bass attack or an unusually clear accent."""
        left, right = np.searchsorted(self.frames, [seconds - 0.035, seconds + 0.035])
        frames = self.frames[left:right]
        onset = self.onset[left:right]
        broad = frames[onset > self.onset_floor]
        bass = frames[self.bass[left:right] >= self.bass_floor]
        if len(broad) and len(bass) and np.any(np.abs(broad[:, None] - bass) <= BREAK_PEAK_ALIGNMENT_SECONDS):
            return True
        peak = float(onset.max(initial=0))
        return peak > self.strong_onset and self._stands_out(seconds, peak)

    def attack_strength(self, seconds):
        """Ungated attack and bass strength, for ranking hits within one song."""
        attack = _local_peak(self.frames, self.onset, seconds) / self.strong_onset
        bass = _local_peak(self.frames, self.bass, seconds) / self.bass_floor
        return min(2.0, attack) + 0.35 * min(2.0, bass)

    def chord_confidence(self, seconds):
        """Rank eligible paired-hit cues by their attack and bass strength."""
        if not self.supports_break(seconds):
            return 0.0
        attack = _local_peak(self.frames, self.onset, seconds) / self.strong_onset
        bass = _local_peak(self.frames, self.bass, seconds) / self.bass_floor
        return min(2.0, attack) + 0.35 * min(2.0, bass)

    def filter(self, timed):
        notes = []
        removed = 0
        for note in timed.chart.notes:
            start = timed.audio_seconds(note.beat)
            if getattr(note, "brk", False) and not self.supports_break(start):
                note = replace(note, brk=False)
                removed += 1
            if isinstance(note, Slide) and any(path.brk for path in note.paths):
                seconds_per_beat = 60 / timed.chart.bpm_at(note.beat)
                paths = []
                for path in note.paths:
                    landing = start + float(path.wait + path.travel_beats) * seconds_per_beat
                    if path.brk and not self.supports_break(landing):
                        path = replace(path, brk=False)
                        removed += 1
                    paths.append(path)
                note = replace(note, paths=tuple(paths))
            notes.append(note)
        return TimedChart(ChartData(timed.chart.tempo, notes).canonical(), timed.first, timed.issues), removed
