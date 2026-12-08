# Phase 5 spatial arrangement

Run from the composer directory after installing the package. Use the original MP3
and the Phase 1 cache for that audio.

~~~powershell
python -m astrodx.where reports/Song.what.json data/Song.features.npz "path\to\track.mp3" --out reports/Song.adx --report reports/where.json
~~~

The arranger tries rotations and reflections while assigning onsets, holds, and
slide travel to two hands. If a selected motif cannot be placed, the arranger
tries the remaining Phase 4 candidates in order, then simplifies to taps. The
report records any simplification or dropped moment. Tempo changes and the
first-beat offset come from the cache and are checked against every timing
anchor. The exported Simai is reparsed before the archive is written.

The hand schedule checks timing, occupied buttons, travel time, and supported
slide geometry. This is a model of playability. Use AstroDX playtesting to
judge hand movement, transitions, difficulty, and musical feel. Open the ADX
archive in AstroDX, or use the ZIP extension to extract its level folder manually.


## Charting rules from playtesting

- Leave a held button free at the release timestamp, including when the next
  gesture is another hold. A gesture on a different pad can use the free hand.
- Keep a slide's landing pad clear for at least half a beat at BPM 160 and
  below. This arranger uses a full beat above 160. Allow the sliding hand
  recovery time before a two-hand chord, even away from the landing pad.
- Keep taps and stars clear of the pads the slide hand is passing through.
  A pad stays reserved for 0.1 s after the star passes it, because a tap there
  is already open for early judgment and the sliding hand would splash it.
  Continuous slides reserve their full sweep across each handoff. Extra taps
  move to clear pads while keeping their timing anchors.
- Straight and curved slides must span at least two positions. Auto curves (^)
  may span two or three. Use a directional curve for longer arcs and reserve
  [8:1] for slides of at most three positions.
- Ordinary quick slides use [8:1]. Below BPM 120 use [16:1]. At faster tempos
  the arranger tries [16:1] only for a run of consecutive slides three
  sixteenth notes apart, after normal placements fail.
- Runs of four or more taps on one pad require evenly spaced attacks that
  stand out in the audio. One interleaved tap still counts as part of the run.
  Longer repeats are capped at six hits. A chord that strikes the repeated pad
  continues the run, and a lone hold, slide, or touch played by the other hand
  does not reset it.
- Single taps in breaks and pre-drops get a preference for different buttons. The
  export trims late timing moments after a sustained near-silent tail starts.
- From level 13, spaced active hits are paired up to the share authored Master
  charts use (about 45% of hits at least 0.25 s from both neighbours, 38% from
  0.15 s), strongest attacks first, with chords kept under 27% of hit times.
  Slides mirror into outward slide pairs and holds into hold pairs.
- From level 13, spaced taps launch slides until the song's slide share is
  near 0.6 divided by its active hits per second (at most 35%), so sparser
  songs carry more slides. Below 90 BPM the star waits half a beat. Slide pairs
  never cross.
- From level 13, tap chords where the sound sustains become hold pairs or a
  hold and a tap, half a beat to a beat long, until about 10% of hit times
  start a hold. Most authored Master holds start inside a chord.
