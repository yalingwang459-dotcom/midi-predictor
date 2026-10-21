# Bundled instrument samples

## Piano: Salamander Grand Piano

The piano uses **Salamander Grand Piano**, recorded from a Yamaha C5 by
**Alexander Holm**, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
([legal code](https://creativecommons.org/licenses/by/3.0/legalcode)).
MP3 source: [Tone.js audio, fixed revision efd8296](https://github.com/Tonejs/audio/tree/efd8296360f9526e379bfbe5c1698ff54d6a1d34/salamander).
The [upstream README and license](https://github.com/Tonejs/audio/blob/efd8296360f9526e379bfbe5c1698ff54d6a1d34/salamander/README)
describe the original recording and its license.

Adaptation: selected 25 MP3 recordings from MIDI 24 to 96 in minor thirds,
embedded unchanged as data URLs in piano.json. Per-file source SHA-256 and the
resulting JSON checksum are in manifest.json. Playback transposes the nearest
sample, preserves its recorded decay, filters softer notes and adds a damper
release envelope. This compact Tone.js subset provides **one recorded velocity
layer**, not the full original 16-layer library; no pedal or resonance samples
are included. Attribution does not imply endorsement.

## Other instruments: FluidR3 GM

The other seven instruments include selected MP3 samples from **FluidR3_GM.sf2**, the Fluid General MIDI SoundFont by Frank Wen, rendered for MIDI.js and distributed by the [midi-js-soundfonts project](https://github.com/gleitz/midi-js-soundfonts).

Source snapshot: `044fab8e1456bfafc5776e86dfd6bb8697149aef` (FluidR3_GM directory).
License: **Creative Commons Attribution 3.0 United States** — https://creativecommons.org/licenses/by/3.0/us/ . License legal code: https://creativecommons.org/licenses/by/3.0/us/legalcode .
Upstream license statement: https://github.com/gleitz/midi-js-soundfonts/blob/044fab8e1456bfafc5776e86dfd6bb8697149aef/README.md .

Modifications: extracted data URLs as inert JSON; selected every third semitone from MIDI 24 to 96. Playback pitch-shifts to the nearest sample, and sustained instruments may loop their sample. These are adapted playback assets, not a full SoundFont or recordings of a live performance. Source and adapted-file SHA-256 checksums are recorded in manifest.json. No executable code from the upstream banks is evaluated.

Retain this notice and the license/source links when redistributing these assets. Attribution does not imply endorsement by the authors.

## Native 0.3.1 optional/default SF2 bank

GeneralUser GS 2.0.3 by S. Christian Collins, original SF2 unchanged.
Source revision, SHA256 and byte count: GENERALUSER-SOURCE.json.
Full custom license: GENERALUSER-LICENSE.txt. The author permits music creation
and software-project use, while explicitly recording uncertainty about the
origin of some legacy samples. This is not an independent rights-clearance claim.
Website: https://www.schristiancollins.com/generaluser .
Native playback uses TinySoundFont (MIT), whose LICENSE and NOTICE accompany
the app in Resources/SoundfontLicenses. Not every SF2 modulator is supported.
