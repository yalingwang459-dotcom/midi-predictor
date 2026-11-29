# Public baseline feasibility inventory, v391

**Read-only metadata review; zero model updates, no checkpoint download, no imported remote code, no candidate selection or Studio change.** This is a follow-up to the failed [ordinary-melody context trial](FULL-MELODY-CONTEXT-V389-V390.md), not a claim that a replacement has been trained or benchmarked.

## Verified evidence and access limits

The [SkyTNT MIDI-model project](https://github.com/SkyTNT/midi-model) README and repository LICENSE were retrieved from their primary raw GitHub URLs and archived with content hashes. The README describes a MIDI-event transformer and links the `skytnt/midi-model-tv2o-medium` checkpoint and the Los Angeles MIDI Dataset on Hugging Face. It describes quality filtering as a project update; no independent quality result was obtained here. The repository code LICENSE is Apache 2.0. This does **not** establish checkpoint or training-dataset rights, parameter count, basic-Mac memory use, inference latency or next-single-melody-event suitability.

Hugging Face's model search API and GitHub's commit/tree APIs returned proxy tunnel HTTP403 in this workspace. The allowed raw README/LICENSE endpoints were readable. No policy setting or access control was changed. Consequently the evidence is a content-hashed snapshot of the moving `main` branch, **not a resolved commit**; checkpoint config and weights were not retrieved. This source review does not qualify the model as lightweight or usable under 500 ms on a basic Mac.

The IIL repository/README paths attempted returned404 or were inaccessible. These failures do not prove that a related project does not exist or is unusable; no positive model/config/license evidence was obtained from those paths, so it is not counted as an evaluated alternative. Original failed-attempt receipts remain separate from the successful raw-document snapshot.

A pretrained alternative remains unselected. Before any such alternative is loaded, obtain an accessible official checkpoint/config and its actual terms, inspect the interface and parameter/memory requirements, and benchmark real CPU next-event inference. A repository README or code license cannot substitute for these checks. No download/install action is requested from the user on the basis of this incomplete review.
