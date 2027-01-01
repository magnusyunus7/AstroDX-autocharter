"""Split a song into sections: intro, break, low, mid, build, high, peak and outro.

    python -m astrodx.compose.sections "song.mp3@174@0.06" --level 14 --json sections.json

Each song is measured per bar (MERT vectors, loudness, stems, the structure models) and split on its phrase
lines; the intensity model gives the notes per second each bar should have at the level. The optional hype
model (hype.py) then places section starts and decides the peaks, and the optional corrections learned from
your labels (section_labels.py) rename parts. The tempo is estimated unless given after an @ (BPM, then the
seconds to beat zero). The web app runs this command for its Sections step; the sections it gets are a first
draft to fix there.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from astrodx.phrases.embed import bar_bounds, bar_vectors, song_embeddings

from .intensity import IntensityModel, audio_bars, audio_frames
from .structure import confident, downbeat_phase, structure_bars

LOUD, BASS = 0, 1           # columns of the per-bar audio measures (audio_frames)
BREAK_DB = -12.0             # a part this far below the song's full volume is a break...
LOW_DB = -5.5                # ...and this far, low
MID_BASS_DB = -3.0           # full sound has its bass (upper quartile) within this of the song's full bass...
FULL_LOUD_DB = -2.0          # ...or is this loud with the bass cut,
FULL_BASS_FLOOR = -8.0       # unless the bass is this far down
MID_BUSY = 1.1               # a mid-volume part the model expects this busy (against the song mean) is full
FILL_DROP = 3.0              # dB a fake-quiet bar dips below the phrase around it
INTRO_BARS = 20              # an opening that falls quiet within this many bars is an intro
BUILD_BARS = 16              # the drop comes at most this many bars after full sound returns
DROP_CHANGE = 0.5            # timbre change (1 - cosine of MERT means of neighbouring 4-bar blocks) of a drop
CHANGE_STRONG = 0.9          # a change this big always starts a new part within full sound...
SPLIT_FLOOR = 0.6            # ...and so does one in this song's top quarter of changes, if at least this big
PEAK_SHARE = 0.85            # full sound nearly as busy as the busiest is a peak...
DROP_SHARE = 0.7             # ...and a drop much lighter than the busiest is only high;
MID_SHARE = 0.55             # full sound this much lighter than the busiest is mid
VOLUME = {"break": 0, "low": 1, "mid": 2, "full": 3}


def estimate_timing(audio: Path, ffmpeg="ffmpeg", bpm=None):
    """Tempo kept within 110-240 BPM, and the bar phase where onsets and bass land on bar starts."""
    import librosa
    from astrodx.audio.features import extract_dsp
    from astrodx.audio.timing import grid_offset
    from astrodx.dataset.alignment import SAMPLE_RATE as rate, decode_audio
    samples = decode_audio(audio, ffmpeg)
    # Its frames are centred already: librosa's own centring on top put attacks about 45 ms late.
    envelope = librosa.onset.onset_strength(y=samples, sr=rate, center=False)
    given = bpm
    if bpm is None:
        tempo, _ = librosa.beat.beat_track(onset_envelope=envelope, sr=rate, start_bpm=170)
        bpm = float(np.atleast_1d(tempo)[0])
    while bpm < 110:
        bpm *= 2
    while bpm > 240:
        bpm /= 2
    hop = 512 / rate
    times = np.arange(len(envelope)) * hop

    def fit(bpm):
        beat = 60 / bpm
        phases = np.arange(0, beat, 0.004)
        scores = [np.interp(np.arange(phase, times[-1], beat), times, envelope).mean() for phase in phases]
        best = int(np.argmax(scores))
        return scores[best], float(phases[best])

    # librosa's tempo comes in coarse steps (175 reads as 172.27): search finely around it,
    # and keep a whole BPM when it fits nearly as well.
    if given is None:
        candidates = np.arange(bpm * 0.97, bpm * 1.03, 0.02)
        scores = [fit(value)[0] for value in candidates]
        best = float(candidates[int(np.argmax(scores))])
        whole = [value for value in range(int(bpm * 0.97), int(bpm * 1.03) + 2)]
        whole_scores = {value: fit(value)[0] for value in whole}
        rounded = max(whole_scores, key=whole_scores.get)
        bpm = float(rounded) if whole_scores[rounded] >= 0.985 * max(scores) else round(best, 2)
    beat = 60 / bpm
    phase = fit(bpm)[1]
    fine = extract_dsp(samples)                 # its shorter frames place the attacks exactly
    phase = (phase + (grid_offset(fine["frame_seconds"], fine["onset_strength"], bpm, phase) or 0.0)) % beat
    low = librosa.feature.rms(y=librosa.effects.percussive(samples), hop_length=512)[0]
    low_times = np.arange(len(low)) * hop
    downbeat = max(range(4), key=lambda shift: np.interp(np.arange(phase + shift * beat, low_times[-1], 4 * beat),
                                                         low_times, low).mean())
    return round(bpm, 2), round(phase + downbeat * beat, 4)


def _unit(rows):
    rows = (rows - rows.mean(0)) / (rows.std(0) + 1e-6)
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)


def phrase_lines(bars, measures):
    """Bars where four-bar phrases start: the offset where timbre and volume change most, eight-bar lines counted double."""
    unit = _unit(np.asarray(bars, dtype=float))
    change = np.r_[0, 1 - (unit[1:] * unit[:-1]).sum(1)] + np.r_[0, np.abs(np.diff(measures[:, LOUD]))] / 6
    offset = max(range(8), key=lambda shift: change[shift::8].mean() * 2 + change[shift % 4::4].mean()) % 4
    lines = [0] + [bar for bar in range(1, len(measures)) if bar % 4 == offset]
    if len(lines) > 1 and len(measures) - lines[-1] < 2:
        lines.pop()
    return lines


def fake_quiets(measures, lines, full_loud):
    """Bars around a phrase line that dip and come straight back: fills inside a loud section, not a new one."""
    count = len(measures)
    marked = np.zeros(count, bool)
    for line in lines:
        if line < 4 or line + 2 > count:
            continue
        before = np.median(measures[line - 4:line - 2], axis=0)
        after = np.percentile(measures[line:line + 4], 75, axis=0)
        if before[LOUD] - full_loud < LOW_DB or (after[[LOUD, BASS]] < before[[LOUD, BASS]] - 2.0).any():
            continue
        level = np.minimum(before, after)
        for bar in (line - 2, line - 1, line):
            drop = level - measures[bar]
            if bar < count and max(drop[LOUD], drop[BASS]) > FILL_DROP:
                marked[bar] = True
    return marked


def find_sections(bars, measures, targets, stems=None):
    """Sections of a song from its MERT bar vectors, per-bar audio measures (dB) and the model's density targets.

    Boundaries sit on four-bar phrase lines. Volume and bass against the
    song's full level give break, low, mid or full; fake quiets do not count.
    Full sound coming back after a quiet part is a build up to the biggest
    change of sound within 16 bars, the drop, which is a peak until the music
    goes quieter. Other full sound splits where its sound changes a lot for
    this song, and each part is a peak when the model expects it nearly as busy
    as the busiest part, high when somewhat lighter, mid when far lighter. Returns the sections and the
    fake-quiet bars."""
    measures = np.asarray(measures, dtype=float)
    targets = np.asarray(targets, dtype=float)
    count = len(measures)
    lines = phrase_lines(bars, measures)
    active = measures[:, LOUD] > measures[:, LOUD].max() - 40
    full_loud = np.percentile(measures[active, LOUD], 85)
    full_bass = np.percentile(measures[active, BASS], 85)
    quiet_bars = fake_quiets(measures, lines, full_loud)
    unit = _unit(np.asarray(bars, dtype=float))
    song_density = float(targets[active].mean()) if active.any() else 1.0
    blocks = []
    for start, end in zip(lines, lines[1:] + [count]):
        keep = [bar for bar in range(start, end) if not quiet_bars[bar]] or list(range(start, end))
        loud = float(np.median(measures[keep, LOUD])) - full_loud
        bass = float(np.percentile(measures[keep, BASS], 75)) - full_bass
        density = float(targets[keep].mean())
        if loud < BREAK_DB:
            volume = "break"
        elif loud < LOW_DB:
            volume = "low"
        elif bass >= MID_BASS_DB or (loud >= FULL_LOUD_DB and bass >= FULL_BASS_FLOOR) or density >= MID_BUSY * song_density:
            volume = "full"
        else:
            volume = "mid"
        blocks.append(dict(start=start, end=end, volume=volume, loud=loud, timbre=unit[keep].mean(0), density=density,
                           change=1.0))
    for previous, block in zip(blocks, blocks[1:]):
        a, b = previous["timbre"], block["timbre"]
        block["change"] = float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    for number in range(1, len(blocks) - 1):        # a lone fading block joins the louder side
        before, block, after = blocks[number - 1:number + 2]
        if VOLUME[before["volume"]] > VOLUME[block["volume"]] > VOLUME[after["volume"]]:
            block["volume"] = before["volume"]
    quiet = next((n for n, block in enumerate(blocks) if block["volume"] in {"break", "low"}), None)
    if quiet is not None and blocks[quiet]["start"] <= INTRO_BARS:
        for block in blocks[:quiet]:              # an intro that falls quiet is at most mid
            if block["volume"] == "full":
                block["volume"] = "mid"
    names = [None if block["volume"] == "full" else block["volume"] for block in blocks]
    full = lambda n: blocks[n]["volume"] == "full"

    def density(numbers):
        return float(np.average([blocks[n]["density"] for n in numbers],
                                weights=[blocks[n]["end"] - blocks[n]["start"] for n in numbers]))

    number = 0
    while number < len(blocks):                   # builds and their drops
        if full(number) and number and blocks[number - 1]["volume"] in {"break", "low"}:
            reach = [n for n in range(number + 1, len(blocks))
                     if blocks[n]["start"] - blocks[number]["start"] <= BUILD_BARS and all(map(full, range(number, n + 1)))]
            drop = max(reach, key=lambda n: blocks[n]["change"], default=None)
            if drop is not None and blocks[drop]["change"] >= DROP_CHANGE:
                names[number:drop] = ["build"] * (drop - number)
                number = drop
                while number < len(blocks) and full(number):
                    names[number] = "peak"
                    number += 1
                continue
        number += 1
    last = max((n for n, block in enumerate(blocks) if block["loud"] > BREAK_DB), default=len(blocks) - 1)
    closing = last                                 # the closing full part winds down: high at most
    while closing > 0 and full(closing - 1) and blocks[closing]["change"] < CHANGE_STRONG:
        closing -= 1
    # other full sound splits where its sound changes a lot for this song: in a song that never
    # goes quiet these are the only boundaries
    open_changes = [blocks[n]["change"] for n in range(1, len(blocks)) if full(n) and names[n] is None]
    split = min(CHANGE_STRONG, max(SPLIT_FLOOR, float(np.percentile(open_changes, 75)))) if open_changes else CHANGE_STRONG
    runs, new_part = [], set()
    for number in range(len(blocks)):
        if full(number) and names[number] is None:
            if runs and runs[-1][-1] == number - 1 and blocks[number]["change"] < split:
                runs[-1].append(number)
            else:
                runs.append([number])
                new_part.add(number)
    drops = []
    for number, name in enumerate(names):
        if name == "peak":
            if drops and drops[-1][-1] == number - 1:
                drops[-1].append(number)
            else:
                drops.append([number])
    busiest = max([density(run) for run in runs] + [blocks[n]["density"] for drop in drops for n in drop], default=0.0)
    for run in runs:
        share = density(run) / busiest if busiest else 1.0
        for number in run:
            names[number] = ("peak" if share >= PEAK_SHARE and number < closing
                             else "high" if share >= MID_SHARE else "mid")
    for drop in drops:
        for number in drop:
            if density(drop) < DROP_SHARE * busiest or (number >= closing and blocks[closing]["volume"] == "full"):
                names[number] = "high"
    sections = []
    for block, name in zip(blocks, names):
        number = blocks.index(block)
        if sections and ((sections[-1]["name"] == name and number not in new_part) or block["end"] - block["start"] < 2):
            sections[-1]["end_bar"] = block["end"]
        else:
            sections.append({"start_bar": block["start"], "end_bar": block["end"], "name": name, "tier": name})
    for section in sections:
        section["tier"] = {"build": "high"}.get(section["name"], section["name"])
    if sections and sections[0]["name"] in {"mid", "low", "break"}:
        sections[0]["name"] = "intro"
    tail = blocks[last]
    if len(sections) > 1 and sections[-1]["name"] in {"mid", "low", "break"}:
        sections[-1]["name"] = "outro"
    elif sections and sections[-1]["start_bar"] < tail["start"]:
        sections[-1]["end_bar"] = tail["start"]
        tier = "mid" if tail["volume"] != "full" else "high"
        sections.append({"start_bar": tail["start"], "end_bar": count, "name": "outro", "tier": tier})
    elif sections:
        sections[-1]["name"] = "outro"
    return sections, quiet_bars


# ---- sections from the structure models (structure.py) -------------------------------------------

DROP_P = 0.5            # Raveform drop probability of a block that is drop-level sound
STRONG_DROP_P = 0.9     # ...and of the block a build leads into
QUIET_P = 0.5           # Raveform breakdown probability of a quiet block
RISE_P = 0.25           # a quiet block this sure of drop already is building
SPLIT_P = 0.35          # model boundary activation that starts a new part
LABEL_SWAP = 0.25       # Harmonix top label must lead by this to split a part (verse -> chorus)
PEAK_GAP = 0.15         # a drop part within this of the song's strongest drop part is a peak...
HIGH_GAP = 0.6          # ...within this, high; further, mid
OUTRO_P = 0.4           # Harmonix outro probability of an outro block
INTRO_P = 0.3           # intro probability (either model) of an opening part named intro


def structure_lines(boundary, count):
    """Four-bar phrase lines on the offset where the models put their section boundaries (eight-bar lines double)."""
    boundary = np.asarray(boundary, dtype=float)
    offset = max(range(8), key=lambda shift: boundary[shift::8].sum() * 2 + boundary[shift % 4::4].sum()) % 4
    lines = [0] + [bar for bar in range(2, count) if bar % 4 == offset]   # no one-bar opening block
    if len(lines) > 1 and count - lines[-1] < 2:
        lines.pop()
    return lines


def find_sections_structured(measures, structure):
    """Sections from the structure models' per-bar probabilities (structure.structure_bars) and audio measures.

    Each four-bar block is drop-level when the EDM model hears a drop, quiet
    when it hears a breakdown, and in between otherwise. Parts run over blocks
    of one kind and split where either model marks a boundary or the pop model
    turns from verse to chorus. Quiet parts are low, or break when far below the
    song's full volume. Blocks after a quiet part that lead into a full drop
    are a build. Drop parts are ranked by how surely they are a drop, less any
    cooldown, plus chorus over verse: the strongest are peak, then high, then
    mid. The opening part is the intro when either model says so, and closing
    blocks the pop model calls outro are the outro."""
    from .structure import column
    measures = np.asarray(measures, dtype=float)
    structure = np.asarray(structure, dtype=float)
    count = min(len(measures), len(structure))
    measures, structure = measures[:count], structure[:count]
    P = {name: structure[:, column(name)] for name in (
        "raveform:drop", "raveform:breakdown", "raveform:cooldown", "raveform:intro", "raveform:intro2",
        "raveform:outro", "harmonix:intro", "harmonix:outro", "harmonix:chorus", "harmonix:verse",
        "harmonix:bridge", "harmonix:inst", "harmonix:break", "boundary")}
    lines = structure_lines(P["boundary"], count)
    active = measures[:, LOUD] > measures[:, LOUD].max() - 40
    full_loud = np.percentile(measures[active, LOUD], 85)
    quiet_bars = fake_quiets(measures, lines, full_loud)
    harmonix = structure[:, :10]
    blocks = []
    for start, end in zip(lines, lines[1:] + [count]):
        keep = [bar for bar in range(start, end) if not quiet_bars[bar]] or list(range(start, end))
        p = {name: float(values[keep].mean()) for name, values in P.items()}
        p["boundary"] = float(P["boundary"][max(0, start - 1):start + 1].max()) if start else 1.0
        top = harmonix[keep].mean(0)
        order = np.argsort(top)[::-1]
        loud = float(np.median(measures[keep, LOUD])) - full_loud
        kind = ("drop" if p["raveform:drop"] >= DROP_P else
                "quiet" if p["raveform:breakdown"] >= QUIET_P or loud < LOW_DB else "other")
        blocks.append(dict(start=start, end=end, p=p, kind=kind, loud=loud, label=int(order[0]),
                           lead=float(top[order[0]] - top[order[1]])))
    # parts: runs of one kind, split at model boundaries and at a confident change of pop label
    parts = []
    for number, block in enumerate(blocks):
        previous = blocks[number - 1] if number else None
        new = (previous is None or block["kind"] != previous["kind"] or block["p"]["boundary"] >= SPLIT_P
               or (block["label"] != previous["label"] and block["lead"] >= LABEL_SWAP
                   and previous["lead"] >= LABEL_SWAP))
        if new:
            parts.append([number])
        else:
            parts[-1].append(number)
    names = [None] * len(blocks)

    def mean(numbers, key):
        return float(np.mean([blocks[n]["p"][key] for n in numbers]))

    for number, block in enumerate(blocks):
        if block["kind"] == "quiet":
            names[number] = "break" if block["loud"] < BREAK_DB else "low"
    # builds: after quiet, up to the first full drop; quiet blocks already rising toward the drop count too
    for number in range(1, len(blocks)):
        if blocks[number]["kind"] == "quiet" or blocks[number - 1]["kind"] != "quiet":
            continue
        reach = [n for n in range(number, len(blocks)) if blocks[n]["start"] - blocks[number]["start"] <= BUILD_BARS]
        drop = next((n for n in reach if blocks[n]["p"]["raveform:drop"] >= STRONG_DROP_P), None)
        if drop is None:
            continue
        first = number
        while first - 1 >= 0 and blocks[first - 1]["kind"] == "quiet" and blocks[first - 1]["p"]["raveform:drop"] >= RISE_P:
            first -= 1
        for n in range(first, drop):
            names[n] = "build"
    # drop blocks ranked against the strongest: how surely a drop, less cooldown, chorus over verse
    def strength(block):
        p = block["p"]
        return (p["raveform:drop"] - p["raveform:cooldown"] - 0.5 * p["raveform:breakdown"]
                + 0.25 * (p["harmonix:chorus"] - p["harmonix:verse"]))
    drops = [n for n, block in enumerate(blocks) if names[n] is None and block["kind"] == "drop"]
    best = float(np.percentile([strength(blocks[n]) for n in drops], 90)) if drops else 0.0
    for n in drops:
        value = strength(blocks[n])
        names[n] = "peak" if value >= best - PEAK_GAP else "high" if value >= best - HIGH_GAP else "mid"
        if names[n] == "peak" and blocks[n]["p"]["harmonix:outro"] >= OUTRO_P - 0.1:
            names[n] = "high"                     # the song is winding down
    for number, name in enumerate(names):
        if name is None:
            names[number] = "mid"
    # a single block unlike both neighbours inside one part takes their name
    part_of = {n: index for index, part in enumerate(parts) for n in part}
    for n in range(1, len(blocks) - 1):
        if (names[n - 1] == names[n + 1] != names[n] and part_of[n - 1] == part_of[n] == part_of[n + 1]
                and names[n] in {"peak", "high", "mid", "low", "break"}):
            names[n] = names[n - 1]
    # intro and outro
    opening = parts[0]
    if (mean(opening, "harmonix:intro") >= INTRO_P or mean(opening, "raveform:intro") + mean(opening, "raveform:intro2") >= INTRO_P
            or blocks[opening[0]]["kind"] != "drop"):
        for n in opening:
            if names[n] != "build":
                names[n] = "intro"
    number = len(blocks) - 1
    while number > 0 and (blocks[number]["p"]["harmonix:outro"] >= OUTRO_P or blocks[number]["loud"] < BREAK_DB):
        names[number] = "outro"
        number -= 1
    if names[-1] != "outro" and len(blocks) > 1:
        names[-1] = "outro"
    sections = []
    for block, name in zip(blocks, names):
        if sections and sections[-1]["name"] == name:
            sections[-1]["end_bar"] = block["end"]
        else:
            sections.append({"start_bar": block["start"], "end_bar": block["end"], "name": name})
    for section in sections:
        section["tier"] = {"build": "high", "intro": "mid", "outro": "mid"}.get(section["name"], section["name"])
    return sections, quiet_bars


def song_structure(audio: Path, require_confident=True):
    """The structure models' activations (structure.structure_frames), or None when they are not installed
    or (with require_confident) do not recognise the song's form (structure.confident)."""
    try:
        import allin1_infer  # noqa: F401
    except ImportError:
        return None
    from .structure import MODEL_DIR, RAVEFORM_FILE
    if not (MODEL_DIR / RAVEFORM_FILE).is_file():
        return None
    from .structure import confident, structure_frames
    frames = structure_frames(audio)
    return frames if confident(frames) or not require_confident else None


def bar_reading(row):
    """What each structure model hears in a bar, for the page: its most likely label and how sure it is."""
    from .structure import HARMONIX_LABELS, RAVEFORM_LABELS
    pop, edm = row[:len(HARMONIX_LABELS)], row[len(HARMONIX_LABELS):len(HARMONIX_LABELS) + len(RAVEFORM_LABELS)]
    return {"pop": f"{HARMONIX_LABELS[int(pop.argmax())]} {pop.max():.0%}",
            "edm": f"{RAVEFORM_LABELS[int(edm.argmax())]} {edm.max():.0%}"}


def song_stems(audio: Path, bounds, ffmpeg="ffmpeg", cache_dir=Path("data/stems")):
    """Per-bar stem measures (stems.BAR_COLUMNS), or None when Demucs is not installed."""
    try:
        from .stems import stem_bars, stem_frames
        seconds, values = stem_frames(audio, ffmpeg, cache_dir)
    except ImportError:
        return None
    return stem_bars(seconds, values, bounds)


def song_bars(audio: Path, model: IntensityModel, snapshot: Path, bpm, first, *, level=14.0, ffmpeg="ffmpeg",
              device=None, arrangement=None, stems_cache=Path("data/stems")):
    """Everything measured per bar on a fixed tempo: MERT vectors, audio measures (dB), density shape and targets,
    stem measures (None without Demucs)."""
    seconds, frames = song_embeddings(audio, snapshot, ffmpeg=ffmpeg, device=device)
    duration = float(seconds[-1]) + 0.02
    tempo = [(Fraction(0), bpm)]
    bounds = bar_bounds(tempo, first, duration)
    bars = bar_vectors(seconds, frames, bounds)
    frame_seconds, values = audio_frames(audio, ffmpeg, Path(snapshot).parent / "loudness")
    loudness = audio_bars(frame_seconds, values, bar_bounds(tempo, first, float(frame_seconds[-1]) + 0.05), len(bars))
    shape = model.shape(bars, loudness)
    targets = model.targets(bars, loudness, level, bpm)
    stems = song_stems(audio, bounds[:len(bars)], ffmpeg, stems_cache)
    if stems is not None and arrangement is not None:
        shape = arrangement.shape(shape, stems)
        targets = arrangement.targets(model, model.shape(bars, loudness), stems, level, bpm)
    measures = bar_vectors(frame_seconds, values, bounds)
    return dict(bars=bars, measures=measures, shape=shape, targets=targets, stems=stems, bounds=bounds,
                duration=duration)


def bar_start_on_attacks(heard, attacks, bpm):
    """The bar start the structure models hear, moved to the nearest eighth of the grid the attacks lie on: the
    models know which beat starts a bar, but place it tens of milliseconds off."""
    if heard is None:
        return attacks
    eighth = 30 / bpm
    return round((attacks + round((heard - attacks) / eighth) * eighth) % (8 * eighth), 4)


def analyse(audio: Path, model: IntensityModel, snapshot: Path, *, level=14.0, bpm=None, first=None,
            ffmpeg="ffmpeg", device=None, arrangement=None, stems_cache=Path("data/stems"), labeller=None,
            hype=None):
    """hype: a hype.HypeModel; its marks decide which parts are peaks and name the builds into them.
    labeller: a section_labels.SectionLabeller; it renames those parts as your labelled songs suggest."""
    estimated = bpm is None
    given_first = first
    if bpm is None or first is None:
        bpm, estimated_first = estimate_timing(audio, ffmpeg, bpm)
        first = estimated_first if first is None else first
    frames = song_structure(audio, require_confident=False)
    sure = frames is not None and confident(frames)
    if sure and given_first is None:
        first = bar_start_on_attacks(downbeat_phase(frames, bpm), first, bpm)
    found = song_bars(audio, model, snapshot, bpm, first, level=level, ffmpeg=ffmpeg, device=device,
                      arrangement=arrangement, stems_cache=stems_cache)
    bars, measures, shape, targets, stems, bounds, duration = (
        found[key] for key in ("bars", "measures", "shape", "targets", "stems", "bounds", "duration"))
    structure = structure_bars(frames, bounds[:len(bars)]) if frames is not None else None
    if sure:
        sections, quiet_bars = find_sections_structured(measures, structure)
    else:
        sections, quiet_bars = find_sections(bars, measures, targets, stems)
    if hype is not None:
        heard = {**found, "structure": structure}
        sections = hype.sections(heard, sections)
        if labeller is not None:
            sections = labeller.sections(sections, hype.chances(heard))
    for section in sections:
        section["start"] = round(bounds[section["start_bar"]][0], 3)
        section["end"] = round(bounds[section["end_bar"] - 1][1], 3)
        section["notes_per_second"] = round(float(targets[section["start_bar"]:section["end_bar"]].mean()), 2)
    return {
        "title": audio.stem, "audio": audio.resolve().as_uri(), "bpm": bpm, "first": first,
        "tempo_estimated": estimated, "level": level, "duration": round(duration, 2),
        "bars": [{"start": round(start, 3), "end": round(end, 3), "target": round(float(target), 2),
                  "shape": round(float(value), 3), "fake_quiet": bool(quiet),
                  **({"stems": [round(float(v), 2) for v in stems[n]]} if stems is not None else {}),
                  **(bar_reading(structure[n]) if structure is not None and n < len(structure) else {})}
                 for n, ((start, end), target, value, quiet) in enumerate(zip(bounds, targets, shape, quiet_bars))],
        "sections": sections,
    }


LABELS = Path("labels/sections")        # your sections, one JSON per song (kept in git)


def label_path(title, folder=LABELS):
    safe = "".join(c if c.isalnum() or c in " -_.()[]" else "_" for c in title).strip() or "song"
    return Path(folder) / f"{safe}.json"


def load_labels(folder=LABELS):
    """Every saved labelling: {title: {...}} with sections [{start_bar, name}] and fake_quiet [bar]."""
    found = {}
    for path in sorted(Path(folder).glob("*.json")):
        stored = json.loads(path.read_text(encoding="utf-8"))
        found[stored["title"]] = stored
    return found


# How busy each section of yours should be against a high section (1): each bar's share of the notes a chart of
# this level usually has (--sections). Builds ramp from mid to just past high.
SECTION_DENSITY = {"intro": 0.5, "break": 0.3, "low": 0.5, "mid": 0.75, "high": 1.0, "peak": 1.4, "outro": 0.45}
BUILD_DENSITY = (0.75, 1.15)


# Average notes per second of authored Master charts from their first note to their last, by level
# (250 songs of the chart corpus; 15 extrapolated).
LEVEL_NOTES_PER_SECOND = ((11.0, 3.6), (11.5, 3.8), (12.0, 4.2), (12.5, 4.4), (13.0, 4.9), (13.5, 5.6),
                          (14.0, 6.7), (14.5, 7.3), (15.0, 8.0))


def level_notes_per_second(level):
    levels, values = zip(*LEVEL_NOTES_PER_SECOND)
    return float(np.interp(level, levels, values))


# Paced charts stay under that average: players found the average itself hectic, with one finger for each hand.
PACED_SHARE = 0.9


def paced_notes_per_second(level):
    return PACED_SHARE * level_notes_per_second(level)


# Bar times are stored to the millisecond, so an edge can land just after its downbeat and leave that
# hit in the section before. Every edge sits this much early instead.
EDGE_SECONDS = 0.002
# Hands recover in two seconds with few hits. A passage of sections busier than LIGHT_SECTION gets such a
# breather at least this often (level, seconds); popular charts go 15 to 33 s without one at 13+, 33 to 49 s at 14.
LIGHT_SECTION = 0.55
BREATHER_SHARE = 0.5          # of its section's hits: lighter, never empty
BREATHER_SECONDS = 2.0
BREATHER_EVERY = ((13.5, 22.0), (14.0, 32.0))
# A section's name sets its density, its bars' own sound shapes it. Sound is the mean of loudness and new attacks,
# 1 in the song's full bars. Whatever the name, a quiet bar takes at most QUIET_CAP and a full one at least FULL_FLOOR.
QUIET_CAP = ((0.0, 0.15), (0.25, 0.38), (0.5, 0.62), (0.75, 1.05), (0.95, 1.4))
FULL_FLOOR = ((0.5, 0.2), (0.75, 0.4), (0.95, 0.6))
SHAPE_LIMITS = (0.6, 1.15)    # a bar against the middle bar of its section
SAME_SOUND = 0.1              # bars this close to their phrase's sound get its density, so rhythms can repeat


def _bar_edges(stored):
    """Seconds where bar n starts, also past the last stored bar."""
    starts = [float(value) for value in stored["bar_starts"]]
    bar = (starts[-1] - starts[0]) / max(1, len(starts) - 1)

    def edge(number):
        seconds = starts[number] if number < len(starts) else starts[-1] + bar * (number - len(starts) + 1)
        return max(0.0, seconds - EDGE_SECONDS)
    return edge, bar


def _section_spans(stored):
    """[(first bar, bar after the last, name)] of one saved labelling."""
    marks = sorted((int(item["start_bar"]), item["name"]) for item in stored["sections"])
    count = len(stored["bar_starts"])
    ends = [min(first, count) for first, _ in marks[1:]] + [count]
    return [(first, end, name) for (first, name), end in zip(marks, ends) if end > first]


def section_breathers(stored, level, busyness):
    """Windows (seconds, scale) of a few light beats inside long busy passages.

    Each ends on a four-bar line, so the next phrase starts fresh, and of the lines in reach it takes the one
    where the music is calmest. busyness(start, end) measures the music. The bars before a heavier section
    stay heavy, and a build keeps growing unless it is too long to play without a rest."""
    edge, bar = _bar_edges(stored)
    spans = _section_spans(stored)
    if bar <= 0:
        return []                                       # a single bar has no length to measure
    beat = bar / 4
    length = beat * min(8, int(np.ceil(BREATHER_SECONDS / beat - 0.25)))
    longest = float(np.interp(level, *zip(*BREATHER_EVERY)))
    weight = lambda name: BUILD_DENSITY[0] if name == "build" else SECTION_DENSITY.get(name, 1.0)
    windows = []
    passage = []
    for span in [*spans, None]:
        if span is not None and weight(span[2]) > LIGHT_SECTION:
            passage.append(span)
            continue
        if passage:
            finish = edge(passage[-1][1])
            lines, growing = [], []
            for (first, last, name), after in zip(passage, [*passage[1:], None]):
                inside = range(first + 4, last, 4)
                if name == "build":
                    growing.extend(inside)
                    continue
                heavier = after is not None and (after[2] == "build" or weight(after[2]) > weight(name))
                lines.extend(inside if after is None or heavier else [*inside, last])
            ends, growing = ([edge(line) for line in group if finish - edge(line) >= 4 * BREATHER_SECONDS]
                             for group in (lines, growing))
            since = edge(passage[0][0])
            while finish - since > longest:
                for group, soonest in ((ends, longest / 2), (ends, longest / 4), (growing, longest / 2)):
                    near = [end for end in group if soonest <= end - length - since <= longest]
                    if near:
                        chosen = min(near, key=lambda end: busyness(end - length, end))
                        break
                else:
                    chosen = min((end for end in [*ends, *growing] if end - length - since > longest), default=None)
                if chosen is None:
                    break
                name = next(name for first, last, name in passage if edge(first) < chosen <= edge(last))
                windows.append((chosen - length, chosen, BREATHER_SHARE * weight(name)))
                since = chosen
        passage = []
    return windows


def section_shape(stored, level, loudness, busyness):
    """Windows (seconds, scale) that fit each bar to what it sounds like, then the light beats.

    Sections say what a part is; a build that drops to near silence or a loud bar in a break still has to be
    charted as it sounds. loudness(start, end) and busyness(start, end) measure the music."""
    edge, _ = _bar_edges(stored)
    spans = _section_spans(stored)
    count = len(stored["bar_starts"])
    if count < 2:
        return []
    measures = np.array([[measure(edge(bar), edge(bar + 1)) for measure in (loudness, busyness)]
                         for bar in range(count)], dtype=float)
    sound = (measures / np.maximum(1e-9, np.quantile(measures, 0.9, axis=0))).mean(axis=1)
    scales = np.full(count, np.nan)             # bars before the first label keep the chart's own pacing
    for first, last, name in spans:
        last = min(last, count)
        part = sound[first:last].copy()
        for start in range(0, len(part), 4):
            phrase = part[start:start + 4]
            middle = np.median(phrase)
            phrase[np.abs(phrase - middle) <= SAME_SOUND] = middle
        if name == "build":
            places = (np.arange(len(part)) // 2 * 2 + 1) / max(2, len(part))      # grows every two bars
            base = BUILD_DENSITY[0] + (BUILD_DENSITY[1] - BUILD_DENSITY[0]) * np.minimum(1, places)
        else:
            base = np.full(len(part), SECTION_DENSITY.get(name, 1.0))
        shaped = base * np.clip(part / max(1e-9, np.median(part)), *SHAPE_LIMITS)
        floor = np.where(part >= FULL_FLOOR[0][0], np.interp(part, *zip(*FULL_FLOOR)), 0.0)
        scales[first:last] = np.minimum(np.maximum(shaped, floor), np.interp(part, *zip(*QUIET_CAP)))
    windows = [(edge(bar), edge(bar + 1), float(scale)) for bar, scale in enumerate(scales)
               if np.isfinite(scale) and edge(bar + 1) > edge(bar)]
    for start, end, scale in section_breathers(stored, level, busyness):
        quietest = min((value for low, high, value in windows if low < end and start < high), default=scale)
        windows.append((start, end, min(scale, quietest)))
    return windows


def section_pacing(stored):
    """Density windows and ramps (seconds, scale) for the composer from one saved labelling (a labels JSON)."""
    edge, _ = _bar_edges(stored)
    marks = sorted((int(item["start_bar"]), item["name"]) for item in stored["sections"])
    windows, ramps = [], []
    for number, (first, name) in enumerate(marks):
        final = number + 1 == len(marks)
        start = edge(first)
        end = edge(len(stored["bar_starts"])) + 600.0 if final else edge(marks[number + 1][0])
        if end <= start:
            continue
        if name == "build":
            ramps.append((start, end, *BUILD_DENSITY))
        elif name in SECTION_DENSITY:
            windows.append((start, end, SECTION_DENSITY[name]))
    return windows, ramps


def section_phrase_grid(stored):
    """Phrase lines (every four bars from each section start) and section starts of one saved labelling, for
    the composer: patterns change only on these lines."""
    marks = sorted({int(item["start_bar"]) for item in stored["sections"]})
    count = int(stored.get("bar_count") or len(stored["bar_starts"]))
    lines = set()
    for number, start in enumerate(marks):
        end = marks[number + 1] if number + 1 < len(marks) else count
        lines.update(range(start, end, 4))
    if marks:                                   # the bars before the first label, counted back from it
        lines.update(range(marks[0] % 4, marks[0], 4))
    lines.add(0)
    lines.add(count)
    return frozenset(lines), frozenset(marks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("songs", nargs="+", help="audio files, each optionally followed by @BPM or @BPM@FIRST")
    parser.add_argument("--level", type=float, default=14.0)
    parser.add_argument("--model", type=Path, default=Path("data/intensity-model.npz"))
    parser.add_argument("--arrangement", type=Path, default=Path("data/arrangement-model.npz"),
                        help="stem correction to the density model, used when the file exists")
    parser.add_argument("--section-model", type=Path, default=Path("data/section-model.pkl"),
                        help="corrections to the naming learned from your labels, used when the file exists")
    parser.add_argument("--hype-model", type=Path, default=Path("data/hype-model.pkl"),
                        help="hype passages and section starts learned from osu! maps, used when the file exists")
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--json", type=Path, help="write the analysis of every song here")
    args = parser.parse_args()
    model = IntensityModel.load(args.model)
    arrangement = None
    if args.arrangement.is_file():
        from .arrangement import ArrangementModel
        arrangement = ArrangementModel.load(args.arrangement)
    labeller = None
    if args.section_model.is_file():
        from .section_labels import SectionLabeller
        labeller = SectionLabeller.load(args.section_model)
    hype = None
    if args.hype_model.is_file():
        from .hype import HypeModel
        hype = HypeModel.load(args.hype_model)
    songs = []
    for item in args.songs:
        path, numbers = item, []
        while "@" in path and path.rsplit("@", 1)[1].replace(".", "").replace("-", "").isdigit():
            path, number = path.rsplit("@", 1)
            numbers.insert(0, float(number))
        bpm, first = (numbers + [None, None])[:2]
        result = analyse(Path(path), model, args.snapshot, level=args.level, bpm=bpm, first=first,
                         arrangement=arrangement, labeller=labeller, hype=hype, ffmpeg=args.ffmpeg)
        print(f"{result['title']}: {result['bpm']} BPM, " + ", ".join(
            f"{section['name']} {section['start']:.0f}s" for section in result["sections"]), flush=True)
        songs.append(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(songs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
