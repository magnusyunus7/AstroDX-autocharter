"""Preview how the intensity model reads songs: density per bar and sections, beside the audio.

    python -m astrodx.compose.sections "song.mp3" "other.mp3@174" --level 14 --out sections.html
    python -m astrodx.compose.sections --from-json sections.json --serve 8765

Each song is analysed as `--reference-only` would see it: MERT bar vectors and
loudness measures go through the intensity model for the density line, and
`find_sections` splits the song on its phrase lines into intro, break, low,
mid, build, high, peak and outro, with fake quiets (a bar or two that dips and
comes straight back) marked but kept inside their section. The tempo is estimated unless given after an @. The page plays the
audio with a playhead on the timeline, so the sections can be checked by ear.
Opened from disk it plays the files directly; `--serve PORT` serves the page and
the audio from localhost instead, for browsers that refuse local files.
"""

import argparse
import html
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
    from astrodx.dataset.alignment import decode_audio
    rate = 22050
    samples = decode_audio(audio, ffmpeg, sample_rate=rate)
    envelope = librosa.onset.onset_strength(y=samples, sr=rate)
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
        first = downbeat_phase(frames, bpm) or first      # the models' downbeats beat onset-based phase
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


PAGE = Path(__file__).with_name("sections_page.html")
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


def remap_labels(stored, bar_starts):
    """Saved labels moved onto another bar grid (the analysis changed its beat zero) by their times."""
    old = stored.get("bar_starts") or []
    if not old or (len(old) == len(bar_starts) and max(abs(a - b) for a, b in zip(old, bar_starts)) < 0.05):
        return stored
    nearest = lambda bar: int(np.argmin(np.abs(np.asarray(bar_starts) - old[min(bar, len(old) - 1)])))
    sections = {}
    for section in stored["sections"]:
        sections[nearest(section["start_bar"])] = section["name"]
    return {**stored, "bar_starts": list(bar_starts), "bar_count": len(bar_starts),
            "sections": [{"start_bar": bar, "name": name} for bar, name in sorted(sections.items())],
            "fake_quiet": sorted({nearest(bar) for bar in stored.get("fake_quiet", [])})}


def labelled_sections(song, labels=None):
    """Your sections for an analysed song (analyse's result) when you have labelled it, on its bar grid with
    start/end times, else None. labels: load_labels() output (read from LABELS when not given)."""
    labels = load_labels() if labels is None else labels
    stored = labels.get(song["title"])
    if not stored or not stored.get("sections"):
        return None
    bars = song["bars"]
    stored = remap_labels(stored, [bar["start"] for bar in bars])
    marks = sorted((min(int(item["start_bar"]), len(bars) - 1), item["name"]) for item in stored["sections"])
    sections = []
    for number, (start, name) in enumerate(marks):
        end = marks[number + 1][0] if number + 1 < len(marks) else len(bars)
        if end <= start:
            continue
        sections.append({"start_bar": start, "end_bar": end, "name": name,
                         "tier": {"build": "high", "intro": "mid", "outro": "mid"}.get(name, name),
                         "start": bars[start]["start"], "end": bars[end - 1]["end"],
                         "notes_per_second": round(float(np.mean([bar["target"] for bar in bars[start:end]])), 2)})
    return sections or None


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


def section_pacing(stored):
    """Density windows and ramps (seconds, scale) for the composer from one saved labelling (a labels JSON)."""
    starts = [float(value) for value in stored["bar_starts"]]
    bar = (starts[-1] - starts[0]) / max(1, len(starts) - 1)
    marks = sorted((int(item["start_bar"]), item["name"]) for item in stored["sections"])
    windows, ramps = [], []
    for number, (first, name) in enumerate(marks):
        last = marks[number + 1][0] if number + 1 < len(marks) else len(starts)
        start = max(0.0, starts[first]) if first < len(starts) else starts[-1] + bar * (first - len(starts) + 1)
        end = starts[last] if last < len(starts) else starts[-1] + bar * (last - len(starts) + 1) + 600.0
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
    lines.add(0)
    lines.add(count)
    return frozenset(lines), frozenset(marks)


def chosen_sections(song, labels=None):
    """The sections to use for a song: yours when you have labelled it, else the analyzer's."""
    return labelled_sections(song, labels) or song["sections"]


GENERATED = Path("reports/generated")    # charts made with the page's Generate button


def generation_command(stored, level, out, python=None):
    """The composer command that charts one song by a labelling (a labels JSON already written to
    stored["path"]): the same as python -m astrodx.compose ... --sections on the command line."""
    import sys
    return [python or sys.executable, "-X", "utf8", "-m", "astrodx.compose", stored["audio"], "--level", str(level),
            "--bpm", str(stored["bpm"]), "--first", str(stored["first"]), "--title", stored["title"],
            "--sections", str(stored["path"]), "--out", str(out), "--trace", str(Path(out).with_suffix(".json"))]


def generate_chart(stored, level, folder=GENERATED, run=None):
    """Chart one song by the sections given (stored: title, audio, bpm, first, bar_starts, sections). Writes
    the sections, the .adx and its trace into folder; returns {"ok", "archive", "notes", "message"}."""
    import os
    import subprocess
    from astrodx.when.data import parse_level
    number = parse_level(str(level))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = label_path(stored["title"], folder).stem
    sections = folder / f"{name}.sections.json"
    sections.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
    out = folder / f"{name} lv{number:g}.adx"
    environment = dict(os.environ)
    for key, default in (("HF_HOME", Path("data/mert/.hf")), ("TORCH_HOME", Path("data/demucs"))):
        if key not in environment and default.is_dir():
            environment[key] = str(default)
    done = (run or subprocess.run)(generation_command({**stored, "path": sections}, level, out), capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", env=environment)
    if done.returncode != 0:
        lines = [line for line in (done.stderr or "").splitlines() if line.strip()]
        return {"ok": False, "message": lines[-1] if lines else f"composer exited with {done.returncode}"}
    report = {}
    for line in reversed((done.stdout or "").splitlines()):
        if line.startswith("{"):
            report = json.loads(line)
            break
    return {"ok": True, "archive": str(out.resolve()), "notes": report.get("note_count"),
            "seconds": report.get("audio_duration_seconds")}


def learn_from_labels(labels=LABELS, run=None):
    """Retrain the corrections from your labels (python -m astrodx.compose.section_labels); returns
    {"ok", "lines"}: what it printed about each song and whether the corrections are now used."""
    import os
    import subprocess
    import sys
    environment = dict(os.environ)
    for key, default in (("HF_HOME", Path("data/mert/.hf")), ("TORCH_HOME", Path("data/demucs"))):
        if key not in environment and default.is_dir():
            environment[key] = str(default)
    done = (run or subprocess.run)([sys.executable, "-X", "utf8", "-m", "astrodx.compose.section_labels",
                                    "--labels", str(labels)], capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", env=environment)
    if done.returncode != 0:
        lines = [line for line in (done.stderr or "").splitlines() if line.strip()]
        return {"ok": False, "lines": lines[-1:] or [f"training exited with {done.returncode}"]}
    return {"ok": True, "lines": [line for line in (done.stdout or "").splitlines() if line.strip()]}


def _audio_path(song):
    from urllib.parse import urlparse
    from urllib.request import url2pathname
    return Path(url2pathname(urlparse(song["audio"]).path))


def serve(songs, level, port, labels=LABELS):
    """Serve the page, each song's audio (with byte ranges, so seeking works) and your labels on localhost."""
    import http.server
    import mimetypes
    import re
    import threading
    paths = [_audio_path(song) for song in songs]
    served = [{**song, "audio": f"audio/{number}"} for number, song in enumerate(songs)]
    body = page(served, level, served_labels=True).encode("utf-8")
    titles = [song["title"] for song in songs]
    starts = [[bar["start"] for bar in song["bars"]] for song in songs]
    jobs, busy = {}, threading.Lock()          # one chart at a time: {song number: status}

    def learn():
        with busy:
            jobs["learn"] = {"state": "running"}
            try:
                result = learn_from_labels(labels)
            except OSError as error:
                result = {"ok": False, "lines": [str(error)]}
            jobs["learn"] = {"state": "done" if result.pop("ok") else "failed", **result}

    def work(number, stored, wanted):
        with busy:
            jobs[number] = {"state": "running", "level": wanted}
            try:
                result = generate_chart(stored, wanted)
            except (OSError, ValueError, KeyError, TypeError) as error:
                result = {"ok": False, "message": str(error)}
            jobs[number] = {"state": "done" if result.pop("ok") else "failed", "level": wanted, **result}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html", "/sections.html"):
                self._send(200, "text/html; charset=utf-8", body)
                return
            if self.path == "/learn":
                self._send(200, "application/json", json.dumps(jobs.get("learn", {"state": "none"})).encode("utf-8"))
                return
            job = re.fullmatch(r"/generate/(\d+)", self.path)
            if job:
                self._send(200, "application/json", json.dumps(jobs.get(int(job[1]), {"state": "none"})).encode("utf-8"))
                return
            label = re.fullmatch(r"/labels/(\d+)", self.path)
            if label and int(label[1]) < len(titles):
                path = label_path(titles[int(label[1])], labels)
                if path.is_file():
                    stored = remap_labels(json.loads(path.read_text(encoding="utf-8")), starts[int(label[1])])
                    self._send(200, "application/json", json.dumps(stored, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(200, "application/json", b'{"sections": [], "fake_quiet": []}')
                return
            match = re.fullmatch(r"/audio/(\d+)", self.path)
            if not match or int(match[1]) >= len(paths) or not paths[int(match[1])].is_file():
                self._send(404, "text/plain", b"not found")
                return
            path = paths[int(match[1])]
            size = path.stat().st_size
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            start, end = 0, size - 1
            if wanted:
                if wanted[1]:
                    start = int(wanted[1])
                    end = int(wanted[2]) if wanted[2] else size - 1
                elif wanted[2]:
                    start = max(0, size - int(wanted[2]))
                end = min(end, size - 1)
            with path.open("rb") as handle:
                handle.seek(start)
                data = handle.read(end - start + 1)
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Type", kind)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            if wanted:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path == "/learn":
                if busy.locked():
                    self._send(409, "text/plain", b"busy with another job")
                    return
                jobs["learn"] = {"state": "running"}
                threading.Thread(target=learn, daemon=True).start()
                self._send(200, "application/json", b"{}")
                return
            label = re.fullmatch(r"/(labels|generate)/(\d+)", self.path)
            if not label or int(label[2]) >= len(titles):
                self._send(404, "text/plain", b"not found")
                return
            number = int(label[2])
            try:
                sent = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                stored = {"title": titles[number], "audio": str(paths[number]),
                          "bpm": sent["bpm"], "first": sent["first"], "bar_count": int(sent["bar_count"]),
                          "bar_starts": [round(float(value), 4) for value in sent["bar_starts"]],
                          "sections": [{"start_bar": int(item["start_bar"]), "name": str(item["name"])}
                                       for item in sent["sections"]],
                          "fake_quiet": sorted(int(bar) for bar in sent.get("fake_quiet", []))}
                if label[1] == "generate":
                    from astrodx.when.data import parse_level
                    wanted = str(sent["level"]).strip()
                    parse_level(wanted)
                    if not stored["sections"]:
                        raise ValueError("no sections to chart")
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, "text/plain", str(error).encode())
                return
            if label[1] == "generate":
                if busy.locked():
                    self._send(409, "text/plain", b"busy with another job")
                    return
                jobs[number] = {"state": "running", "level": wanted}
                threading.Thread(target=work, args=(number, stored, wanted), daemon=True).start()
                self._send(200, "application/json", b"{}")
                return
            path = label_path(stored["title"], labels)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
            self._send(200, "application/json", b"{}")

        def _send(self, status, kind, data):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving http://localhost:{port}/", flush=True)
    server.serve_forever()


def page(songs, level, served_labels=False):
    data = json.dumps(songs, ensure_ascii=False).replace("</", "<\\/")
    return (PAGE.read_text(encoding="utf-8").replace("__DATA__", data).replace("__SERVED__", json.dumps(served_labels))
            .replace("__LEVEL__", html.escape(str(level))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("songs", nargs="*", help="audio files, each optionally followed by @BPM or @BPM@FIRST")
    parser.add_argument("--from-json", type=Path, help="reuse an analysis written with --json instead of analysing")
    parser.add_argument("--serve", type=int, metavar="PORT", help="serve the page, audio and labelling on localhost")
    parser.add_argument("--labels", type=Path, default=LABELS, help="folder your section labels are saved in")
    parser.add_argument("--level", type=float, default=14.0)
    parser.add_argument("--model", type=Path, default=Path("data/intensity-model.npz"))
    parser.add_argument("--arrangement", type=Path, default=Path("data/arrangement-model.npz"),
                        help="stem correction to the density model, used when the file exists")
    parser.add_argument("--section-model", type=Path, default=Path("data/section-model.pkl"),
                        help="corrections to the naming learned from your labels, used when the file exists")
    parser.add_argument("--hype-model", type=Path, default=Path("data/hype-model.pkl"),
                        help="hype passages learned from osu! maps (astrodx.compose.hype), used when the file exists")
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--out", type=Path, default=Path("sections.html"))
    parser.add_argument("--json", type=Path, help="also write the analysis as JSON")
    args = parser.parse_args()
    if args.from_json:
        songs = json.loads(args.from_json.read_text(encoding="utf-8"))
        level = songs[0]["level"] if songs else args.level
        if args.serve:
            serve(songs, level, args.serve, args.labels)
        else:
            args.out.write_text(page(songs, level), encoding="utf-8")
            print(f"wrote {args.out}")
        return
    if not args.songs:
        parser.error("give audio files or --from-json")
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
    songs, labels = [], load_labels(args.labels)
    for item in args.songs:
        path, numbers = item, []
        while "@" in path and path.rsplit("@", 1)[1].replace(".", "").isdigit():
            path, number = path.rsplit("@", 1)
            numbers.insert(0, float(number))
        bpm, first = (numbers + [None, None])[:2]
        result = analyse(Path(path), model, args.snapshot, level=args.level, bpm=bpm, first=first, arrangement=arrangement, labeller=labeller,
                         hype=hype, ffmpeg=args.ffmpeg)
        yours = labelled_sections(result, labels)
        print(f"{result['title']}: {result['bpm']} BPM, " + ", ".join(
            f"{section['name']} {section['start']:.0f}s" for section in (yours or result["sections"]))
            + (" (your labels)" if yours else ""), flush=True)
        songs.append(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(songs, args.level), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(songs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    if args.serve:
        serve(songs, args.level, args.serve, args.labels)


if __name__ == "__main__":
    main()
