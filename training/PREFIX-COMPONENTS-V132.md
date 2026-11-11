# v132: read-only same-context component audit

All four fixed v131 final512 models were reloaded. All120 native96 trajectories reproduce the saved events exactly. At each of11520 actual generated contexts, evaluate both token/history models from the same seed:23040 component decompositions, plus24 source-context decompositions (six genuine Purcell witnesses per model). No optimization, new weights, ablated rollout, output correction or Studio update.

For every event head, the original GRU logits plus memory-branch logits equal the joint model bitwise. Pitch decisions use the unchanged physical MIDI mask. Saved records include both component modes, joint mode, joint runner-up, each component's winner-versus-runner margin, the other model's joint mode on this exact context, anchor and input hash. Component modes are diagnostics, not separately trained usable models. A negative margin only says that branch favors the joint runner-up over the joint winner; it is not a global causal attribution or musical score.

## Source learning and generated-state persistence differ

On the four real long-repeat exits, seed17 history's core alone still repeats all four; its history branch and joint mode select all four actual exits. Seed29 history core matches only one exit, while the joint model matches all four (the branch alone matches three). Both models retain the two genuine repeated targets. These are the same six TRAIN witnesses, not fresh pieces or musicality approval.

Across all generated contexts, the core alone agrees with joint pitch9404/11520times(81.6%). On identical contexts the other joint model agrees9691/11520times(84.1%). This does not imply identical free-running trajectories: a few early differences can generate different subsequent contexts.

At the first generated event completing a24identical-pitch run, core agrees with joint in all8/8failure cases across the four models. At the first generated event completing24stepwise notes in one direction, core agrees in21/22token cases and32/38history cases. History core has the same direction as joint in38/38such cases. Thus it is not sufficient to blame all deterioration on the new history branch's final logits.

However, at the **first generated note of those same24windows**, core agrees with joint in0/8same-pitch cases. These initial notes can be pitch changes into the subsequently repeated pitch. The persistence finding must not be described as proving the core initiated all failures. The first qualifying run is defined over generated events only; it does not locate the earliest run including observed-prefix attacks.

The posthoc first24event-window summary additionally records all decisions and counterfactual other-model breaks. The other model changes32/92following same-run decisions on token trajectories and19/92on history trajectories. These are pointwise decisions on the original trajectories, not successful alternative continuations or known musically correct labels. This is not a license to switch models, average their outputs or cherry-pick a favorable trajectory.

## Verification and limits

A second process reloads all checkpoints, repeats all120native96trajectories, recomputes every23040same-context and24source component decision and compares the complete decompressed archive byte-for-byte. This is a deterministic rerun of the same implementation, not an independent algorithm or optimizer replay. Trigger booleans are checked against the established rollout diagnostic implementation. No source split, threshold, source record, checkpoint or production decoder changes. The entire BoismortierOp40reservation remains unqueried.

The next controlled hypothesis is whether keeping the original GRU/embeddings fixed while fitting the prefix branch improves this source-fit/trajectory tradeoff. Freezing is not a guaranteed remedy: the original core already had failures. v15 tested a frozen-base parallel-GRU residual on an earlier task/data package without validated benefit; do not call freezing a new untested universal idea. A new v131-specific allocation experiment must retain identical initial tensors/source exposure and both seeds, explicitly disclose fewer trainable parameters, and compare against the cached joint controls. No musicality or minimum-Mac latency claim follows from this diagnostic.
