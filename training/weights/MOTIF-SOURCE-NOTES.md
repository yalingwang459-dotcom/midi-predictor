# Motif plan model — personal research source notes

Model `motif-plan-semi-markov-v1` is a new source-trained episode-duration/exit predictor with posterior-duration generative decoding. It is not the older CC0-only GRUv2 and is not covered by that older model's source-only notice.

Warm lineage v39/v46 and episode training draw on the existing mixed personal research corpus. Source collections:

- OpenScore/StringQuartets, CC0-1.0, revision9be3df2ace482130fe031b9e8a647cdf112ed243, https://github.com/OpenScore/StringQuartets .
- DCMLab/mozart_piano_sonatas, CC BY-NC-SA4.0, revision5337257a5318711e6302cfe85c3f1a6ade3c6271, https://github.com/DCMLab/mozart_piano_sonatas . Hentschel,Neuwirth & Rohrmeier(2021), https://doi.org/10.5334/tismir.63 , https://creativecommons.org/licenses/by-nc-sa/4.0/ . Staff1voice1 candidate extraction, not independently verified lead melody.
- Wang et al.(2020), POP909, ISMIR; https://github.com/music-x-lab/POP909-Dataset , revisiond83e6edba6872a704f5d3b8b32f5cb540088dae6. Repository software MIT notice does not automatically clear underlying song rights.
- music21 v9.7.1 distributed corpus: ONeill tune encodings (John Chambers and collection encoder credits retained in original corpus), Bach SATB soprano scores and hymn title catalogue. Corpus encodings have individual conditions and no blanket commercial license. https://github.com/cuthbertLab/music21 .

Transformations: validated monophonic source paths, observed meter/phase, complete left/right-bounded periodic pitch episodes1..4, unbounded learned duration distribution and conditional exit. No artificial melody marked as an expert continuation of a generated prefix. Source provenance is not a listener musicality label.

Current use is personal noncommercial research, as authorized in this project. Commercial clearance, aesthetic quality and minimum-Mac performance are not certified. Full source-work inventories, split hashes, training/evaluation protocols and limitations are in the repository's training/reports and research documents. No raw source MIDI corpus is included in the update bundle.
