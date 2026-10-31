# Learned source-path retrieval v61 — research only

## Mechanism and scope

Previous independent/head-auxiliary next-event experiments collapsed to local marginal modes. This exploratory alternative learns compatibility between a source prefix and its true eight-event continuation using two 2-layer64-wide GRU encoders, normalized embeddings and symmetric contrastive loss. Seed61042,384updates, balanced48-example batches, AdamW3e-4, temperature0.1 in training contrastive loss only. At generation, choose the highest-scoring valid training-memory path and advance it one accepted event at a time in the diagnostic rollout. No generation temperature, sampling, repeat cap or forced leap is used.

Memory contains4094 source paths, two hash-selected eligible records per training work. Preserve full source pitch intervals, durations, velocities and rests. A single uniform transposition aligns each source path's preceding anchor pitch with the current last note. Reject out-of-MIDI-range paths rather than clamp or rewrite them. Eight notes is the source retrieval horizon, not an upper repetition limit. This reuses source melodic material: it is a learned retrieval predictor, not evidence of unrestricted new composition or weights-only repair. It is NOT integrated into Studio or its keyboard/acceptance API.

## Data and evaluation

148835eligible train records from2049works;19158validation records from266disjointworks. Files checked against existing native-history-v51 manifest. Each prefix and future come from the same validated chronological record, never stitched between records. The memory uses train works only. Short observed context lengths1,3,8,16,32 are sampled during training.

Freeze all memory and49diagnostic inputs before optimization:31reused v59/v60 prompts and18additional validation works (six per style). Continue24notes for every prompt, compare learned context with a cyclically shuffled-context ablation. These are validation diagnostics, not a sealed-test result. Whole-path source retrieval changes the model family; improved variety cannot be attributed solely to the neural compatibility learning.

On49learned-context trajectories: zero full24same; median8distinct pitches,5distinct durations, longest identical-duration run3. Some neighbor-motion stagnation remains, including a23-transition same-or-second run. The shuffled-context ablation also avoids full24same, showing source memory itself contributes variety. Its median repeated interval trigram count13 versus1 for learned contexts indicates a structural difference, not aesthetic approval.

Independent paired matching over all266eligible validation works gives top1 7.14%, shuffled-prefix0.75%, random chance0.38%; median true-future rank24. This tests distinguishing the observed source continuation from other candidate source futures. It is NOT next-note accuracy or a7.14%musicality score, and does not establish that every retrieved training phrase fits a user's melody.

## Artifacts and acceptance

Research weights AND compressed training-only memory are preserved under weights/research with SHA256 metadata. These are not default application weights. Mixed-source permissions remain personal noncommercial research; see weights/MOTIF-SOURCE-NOTES.md. Commercial licensing and redistribution rights are not established.

Three post-pilot fixed diagnostic prompts (F5;C4D4E4;C4D4C4), each24suggested notes, are rendered without note edits using the same GeneralUser soundfont,100BPM,shared gain. MP3 decoding is checked for finite nonzero unclipped audio. A self-contained preview is in review/source-path-v61-preview.html. No matched blind listener acceptance yet; do not offer an installer. Linux search timings exclude initialization,UI,HTTP and Mac hardware; they do not certify the500ms product requirement.
