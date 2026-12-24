# Tools

Run every script from the repo root: `python tools/NAME.py ...`. Most print their usage at the top of the file.

**Need nothing but a chart:** `stamina_check`, `l2_transfer`, `spin_kinds`, `kon_cross`, `kon_comfort`, `kon_ways`, `adx_check`,
`attacks`, `smallvideo`. **Need your own charts first** (`local_corpus.py`, see [docs/ENGINE.md](../docs/ENGINE.md)): nearly
all others, because they compare with official charts.

| For | Scripts |
|---|---|
| Timing and import (composer) | `collect_retime`, `eval_timing`, `import_song`, `make_click_track`, `make_test_song`, `pack_maidata` |
| Your own charts | `local_corpus`, `ours` (loads any chart file) |
| Is this chart too tiring, or too hard for its number? | `stamina_check`, `strain`, `play15`, `play15w`, `zero_comfort`, `ref14plus_whatif` |
| Does it follow the music? | `energy` (heavy and light), `attacks` (notes against attacks), `missed`, `barview`, `grid` |
| Can hands play it? | `either_hand`, `intuitive`, `blind_spots`, `hold_cross`, `centre_holds`, `touch_reach`, `touch_edges`, `touch_flip`, `slide_hands`, `flow_own`, `flow_next`, `flow_study`, `openings`, `orient_test`, `loose_play` |
| Slides | `kon_cross` (arms crossing), `kon_comfort`, `kon_ease`, `kon_ways` (same drawing, other way round), `kon_shape`, `slide_ends`, `slide_rest_ref`, `slide_time_ref`, `umi_place` (umiyuri), `tricks` |
| Spins and runs | `l2_transfer` (spins that change hands), `spin_kinds`, `spin_hands`, `spin_search`, `spin_study`, `tap_figures`, `tap_vocab`, `tap_phrases`, `zero_taps` |
| How official charts are built | `structure`, `ref14plus*`, `l2_figures` (how a rhythm is placed), `l2_soundfit` and `sound_patterns` (which pattern on which sound), `slow_ref`, `crazy*` (the hardest passages), `zero_find`, `zero_ref`, `official_bars` |
| What players like | `appeal`, `liked`, `bankfaults`, `newsong_check` (everything one player complained about) |
| Writing and mending bars | `l2_dsl` (short bar notation), `put_bars`, `fill_bars`, `mix_bars`, `phrase_search`, `phrase_show`, `stitch`, `assemble`, `judge`, `finalcheck`, `adx_check` |
| Learning from recordings | `finger_dots` (fingers on screen), `score_drops`, `loss_map`, `judge_marks`, `video_blind`, `video_cues`, `hand_fit`, `two_players`, `smallvideo` |
| Rebuilding references and models | `research_play`, `cell_hands`, `hand_study`, `train_handlm`, `train_phase`, `round3_eval`, `check_ref`, `clear_ref`, `kon_comfort_ref`, `feel`, `video2_ref`, `transition_study` |
| Measuring the generator | `eval_gen`, `eval_feel`, `eval_place`, `eval_tempo`, `tell_apart` |

Names starting with `kon_`, `l2_` and `zero_` come from the songs the scripts were first written for; these work on any
chart.
