# v57 candidate rejected: melodic stagnation

The listener rejected the candidate for excessive second motion, stiffness and weak musicality. Do not promote the 0.7.0 candidate on the basis of the 24-identical-note regression. That regression remains a narrow engineering result, not acceptance.

The reproducible audit (scripts/audit-melodic-stagnation.py) covers all 966 frozen trajectories. Mean second fraction is 0.6499; median unique pitch count is 4; median unique duration count is 1; median longest identical-duration run is 24. Median consecutive same-or-second transitions is 21. Counting only identical pitches or exact ABAB missed this broader stagnation.

A descriptive comparison uses one first eligible 24-note snapshot per 251 validation compositions: median unique pitches 8, unique durations 3, identical-duration run 7, same-or-second run 5. These contexts are not matched to generated cold starts, so these differences are diagnostics, not a causal or aesthetic superiority test. Do not turn those medians into hard generation limits. Seconds, repeated rhythms and narrow ranges can all be intentional.

Next experimental acceptance must include phrase-level listening and complete closed-loop trajectories, with rhythm, pitch contour and transposed motif recurrence measured together. Preserve the exact failed previews as regression cases. Use separate source-derived training phrases and fixed held-out work IDs; never manufacture ground-truth next notes by forcing a leap after N seconds. Fit continuation/rhythm jointly rather than declaring improved pitch-loop counts sufficient. Any new model must be compared against this rejected candidate with identical prompts, soundfont and loudness; single-note API behavior remains unchanged. No successful retraining is claimed by this audit.

No new installer should be offered until the listener's melodic objection has been addressed. Installed Studio is unchanged.
