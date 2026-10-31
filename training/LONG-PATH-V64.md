# Factorial source-path horizon study v64

The v63 learned-continuation preference pilot still repeats source paths (32/49cases, median8identical paths), so it is not a successful musicality fix. Preserve v61 and do not deploy v63.

v64 tests whether a longer genuinely contiguous source path provides more coherent development, and isolates training versus source-copy effects. Filter existing train records to at least40notes, freeze two hash-selected32future-note paths per eligible training work, plus the old49prompt roster. No musical-output filtering. Never join separate records. Both training arms begin at v61 and use exactly384matched48-example balanced source batches, seed64042, AdamW1e-4. Same context/cut in each arm; target future is either8or32true events. Evaluate every trained model with both8and32-note source memory slices: four fixed cells, no best-of-seed selection. Source memory is identical between cells apart from truncation.

Continue96single-event acceptances per prompt; queue advancement is a research simulation. Measure transposition-normalized8-transition pattern recurrence across ALL memory horizons, so longer source paths cannot conceal the original short-loop failure simply by changing path IDs. Also record same-pitch, duration and neighbor-motion runs. Longer source reuse can preserve existing composition structure; it is not proof of novel composition, learned cadences, or musical approval. Do not call an arbitrary32note cut a formally annotated phrase. Training-source rights remain personal research.

This reused validation comparison cannot authorize an installer. If a structural improvement is found, expose fixed diagnostic recordings alongside the retained baseline for listener review; keep Mac latency and source licensing limitations explicit.

## Results and limits

Training eligibility:339pop,1058traditional,88classical works;2918training-only memory entries. Both training arms completed384matched updates (768total). All four cells returned valid96-note sequences for49prompts, with zero24same.

At fixed8-note memory, extended8-training has47/49periodic-cycle cases and extended32-training49/49, counting at least three exact cycles at fixed8-event resolution with periods8..32. Thus longer target supervision alone does not fix retrieval attractors. With32-note memory these counts are2/49and3/49respectively. This detector also catches transposed32-note motifs repeated three times, so merely renaming a longer source fragment does not hide that failure.

At fixed32-note memory,32-training reduces median identical-duration run from12to6, median same-or-second transition run11to10, and changes median unique pitches13to14 / durations5to7. However its periodic-cycle case count is3rather than2. Therefore most cycle reduction comes from reusing longer genuine source paths, and extra training is not globally superior. The32/32cell is a provisional listening candidate for rhythm/continuity assessment, not an accepted model. Do not promote it based on one favorable metric.

Six fixed A/B recordings compare the retainedv61 against the32/32candidate, using exactly the same three diagnostic starts and32accepted suggestions, same SF2,100BPM,shared gain, no note edits. All outputs are source retrieval with uniform transposition; long fragments reuse more of an existing composition. Source identifiers and all fixed A/B assignments are preserved in the listening report. Unchanged v61 model/memory remain available. No installed Studio or default backend was changed.
