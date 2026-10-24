# Three-repertoire personal adaptation and frozen evaluation — 2026-10-24

Actual data preparation, before/after evaluation and3seed adaptation completed.
Personal/noncommercial research; no desktop integration, installer or deployment.
This is a coarse repertoire pilot, not coverage of every style or style-controlled
inference. Jazz/R&Bhave no independently verified group here.

## Source and rights scope

- Classical piano: existing DCML Mozart source, CC BY-NC-SA4.0, preserving the exact
  12/3/3sonata split; Hentschel, Neuwirth & Rohrmeier(2021), doi:10.5334/tismir.63.
- Cross-composer classical test: OpenScore/StringQuartets, CC0, pinned revision
  9be3df2ace482130fe031b9e8a647cdf112ed243. Exclude all original11work IDs, not merely
  the9training IDs. The remaining10external works were previously inspected in older
  research, so they are not an untouched benchmark.
- Pop songs: Music X Lab POP909, revisiond83e6edba6872a704f5d3b8b32f5cb540088dae6;
  Wang et al.(2020), *POP909: A Pop-song Dataset for Music Arrangement Generation*,
  ISMIR. The repository has an MITsoftware notice; do not infer blanket commercial
  clearance of the underlying compositions/arrangements. Use only the explicit MELODY
  track in canonical song files; ignore BRIDGE, PIANOand every versions-folder file.
- Traditional tunes: music21v9.7.1O'Neill collection, files0001-0050.abcand0051-0100.abc,
  credited to their embedded encoders. Package corpus licensing says encodings are
  distributed with permission and some have restrictions; no blanket commercial
  clearance is claimed. Only a single notated part is admitted. O'Neill's1850denotes
  the tune collection/count, not a claimed year.

Jazzomat access was unavailable during source discovery; unverified repository guesses
were not used. Do not label general pop songs as R&Bor infer subgenres from filenames.
Raw music/notes remain ignored local files. Only code, factual manifests, aggregate
results and generated diagnostics are recorded here. All resulting weights stay local
and are not commercially cleared. No source research triggers an app download.

## Frozen work grouping

The roster/files were frozen BEFOREany model inference. New-source selection uses
stable source/group hashes and admissibility checks, never prediction scores. POPsong
titles are normalized and duplicate canonical IDs reserved together; transposed full
melody fingerprints catch exact variants. Folk titles/fingerprints are grouped before
partitioning. This cannot guarantee discovery of every alternate name, partial quotation
or related melody; that limitation is explicit.

Pop and traditional each use20train,10validation,20test composition groups. Classical
retains12train/3validation sonatas, with test3sonatas plus10external quartets. Movements
of one sonata never cross partitions. Each work/movement contributes at most128evenly
spaced note targets, to reduce long-work domination. Windows within one work still
correlate; do not treat individual notes as independent musical-quality trials.

| Partition | Classical targets | Pop targets | Traditional targets |
| --- | ---: | ---: | ---: |
|Train|4,608|2,553|1,591|
|Validation|1,129|1,280|758|
|Test|2,432|2,508|1,613|

Test totals6,553targets,53composition groups (13classical,20pop,20traditional).
Classical test contains9sonata movements plus10quartet movements. Source claims remain
coarse: named pop melody is stronger role evidence than an unverified violin/staff
candidate. They are not interchangeable dataset quality guarantees.

Durations/gaps use actual score/MIDIquarter units. Performed beat alignment of POP909
was not independently certified; source MIDIgrid metadata is used, not guessed future
chord/key labels. Ties are merged for notation sources, original overlapping note
components are dropped wholesale before duration filtering, and unsupported durations/
navigation/meter changes reset history. No arbitrary chord top-note extraction.

## Training protocol

Start each fixed seed42/43/44from its corresponding balanced-phrase-v10coefficient0.2
checkpoint. Record its own before metrics, then adapt the same model for3epochs with
AdamW0.0003, batch96containing32samples per repertoire. Training samples are drawn
with replacement, but no new compositions are claimed. Each run makes276updates and
presents8,832samples per repertoire. All model inputs remain past-note/observed-meter
features only. Style tags balance sampling/evaluation; they are NOTan oracle input.

Train only next-note pitch/rest/duration/velocity. Do not fabricate phase/cadence labels
for the new sources. Retained auxiliary-head weights are unused and are not certified
after the shared encoder changes. Choose checkpoint by VALIDATIONmean per-repertoire
pitchNLL; test rows and metrics never change training parameters or select a seed.
Three repertoire scores are equally weighted; also report per-composition macro and
classical piano/quartet domains separately. All3seeds are retained, not the best test seed.

```sh
python -m training.cross_style_data --pop /tmp/pop909-cross-style --folk /tmp/studio-ai-tools/lib/python3.12/site-packages/music21/corpus/oneills1850 --quartets /tmp/next-note-corpus-24 --old-quartets /tmp/next-note-corpus --mozart training/data/phrase-distance-personal-v9 --out training/data/cross-style-personal-v11
# Independently run the same command for seeds42/43/44and their matching initial weights:
python scripts/train-cross-style.py --data training/data/cross-style-personal-v11 --out training/runs/cross-style-personal-v11/seed-42 --init training/runs/balanced-phrase-personal-v10/seed-42/42-0.2.pt --seed 42
python scripts/merge-cross-style-runs.py training/runs/cross-style-personal-v11 training/reports/cross-style-personal-v11-evaluation.json
```

## Completed results

Three-seed mean pitch accuracy, same frozen targets before/after:

| Repertoire | Before | After |
| --- | ---: | ---: |
|Classical|34.68%|32.20%|
|Pop songs|18.43%|26.78%|
|Traditional tunes|32.59%|36.58%|
|Equal-weight mean|28.57%|31.85%|

Composition-macro repertoire mean improves27.66%to31.09%. Classical regresses:
piano39.53%to36.00%, quartets30.31%to28.78%. Therefore do not claim every style
improved. Pop's repeat-last baseline is23.92%, so26.78%is only a modest gain over
that simple predictor. Previous44%Mozart-only accuracy is on different works/targets
and must not be compared directly as a rise or fall in general ability.

24self-fed notes from2fixed test works per domain are reported before/after. After
adaptation, pop:428repeats77and some quartet prompts repeat62; other runs still make
persistent scale runs or two-note loops. No musical-quality gate passes and no model
is installed in the app. End-to-end Maclatency, listening and style controllability
remain unverified. The frozen test roster must remain reserved in later experiments.

Artifacts: `reports/cross-style-personal-v11-manifest.json` and matching evaluation
report, including exact work IDs, source hashes, all seeds, baselines and generated
feedback. Regression checks cover title/fingerprint grouping, fixed partitions,
polyphony blockers, metadata isolation and balanced repertoire sampling.
