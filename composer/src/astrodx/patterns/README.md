# Phase 3 motif library

Run from the composer directory after installing it with python -m pip install -e .

~~~powershell
python -m astrodx.patterns mine ../data/maisquared --library data/maisquared-patterns.sqlite3 --report reports/patterns-library.json
python -m astrodx.patterns retrieve data/maisquared-patterns.sqlite3 reports/Song.when.json --out reports/Song.motifs.json
~~~

Mining defaults to slots 4–6 and levels 13+ and above. It uses chart files,
so this stage works with the chart-only copy. The library stores short
one- and two-bar motifs with a normalized ring orientation, relative rhythm,
holds, simple slide paths, and source attribution. The first version skips
touches, pseudo-EACH, complex slides, and simultaneous groups larger than two.
The report counts transitions between adjacent supported one-bar windows.

Retrieval compares ordered start times in beat space. It keeps WHEN's exact
moment positions, tries a two-bar pattern across adjacent occupied bars, and
falls back to a one-bar pattern or a timing-only window. Empty bars stay empty.
Use --exclude-song TITLE for alternate names of the target in a reference
collection. A WHEN plan's title is also excluded when it matches a library
title. Each alternative provides example source and the number of eligible
source songs. Relative ring offsets are 0–7 and durations use 192 ticks per
beat. The returned anchors keep the original WHEN tick resolution.

These are proposals for the next composition phase. Final pattern selection,
hand assignment, spatial arrangement, and whole-chart playability checks
happen later. Keep the local library and corpus data out of Git.
