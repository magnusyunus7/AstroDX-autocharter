# Phase 4 pattern selection

From the composer directory, pass a Phase 2 timing plan and the Phase 3 motif library.

~~~powershell
python -m astrodx.what data/maisquared-patterns.sqlite3 reports/Song.when.json --phrase 74:83:pre-drop --out reports/Song.what.json
~~~

The selector compares up to 16 retrieved alternatives per window and chooses a
sequence. It limits dense stacks during a hold or slide, rapid repeated hits
on the same relative button, and long runs of the exact same motif. Sparse
windows get gentler patterns. An optional phrase directive applies to each
anchor at its full-song timestamp and accepts break, pre-drop, or active.

The JSON compares these checks against the first retrieval choice and keeps
every WHEN anchor. The checks are proxies. Relative ring orientations, final
hand assignment, and whole-chart playability still need the WHERE stage.
