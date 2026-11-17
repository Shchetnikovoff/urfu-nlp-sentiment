# Third-party provenance

No third-party dataset, weights, audio or library binaries are bundled here.
The SHA-256 download list is SOURCES in tools/fetch_inputs.py.

## RuReviews

Source: https://github.com/sismetanin/rureviews
CSV: https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv
License: Apache-2.0, confirmed by the supplied local LICENSE.
Raw CSV SHA-256: db226708d966a1506560136ef85b33ea326eaf6119465d4b1edb5bf9395330fd.
Filtered TSV SHA-256: 4d53f32b9e7d77fce73dad248ba8058e01c8acbf8aaf242149ee90bfe8a4ce60.
Both hashes and the corrected filter output were verified from the local cache.
No fresh network retrieval was performed.

## Piper voices and runtime are different artifacts

Voices: ru_RU-denis-medium and ru_RU-dmitri-medium.
Sources:
https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/denis/medium
https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU/dmitri/medium
The supplied MODEL_CARD files declare CC0 for their voice datasets.
The lead inspected repository metadata on 2026-11-17 and reported license=mit
for rhasspy/piper-voices. This is repository-level metadata, not a separate
license declaration for either individual voice model. The supplied model
cards establish CC0 for the datasets only. No stronger per-model licensing
claim is made here; that distinction must remain visible at publication.

The installed piper-tts 1.8.0 runtime metadata declares GPL-3.0-or-later:
https://github.com/OHF-Voice/piper1-gpl
This runtime declaration does not establish the voice weights' license and
does not choose a license for this project's own code. Publication review must
resolve compatibility with the future own-code license. TODO Daniil: make
that decision; no license compatibility conclusion is supplied by this package.
The runtime is not bundled; it remains an external pinned dependency.

## Vosk

Model source: https://alphacephei.com/vosk/models
Archive: https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip
Declared license: Apache-2.0, per the supplied model provenance.
Archive SHA-256: 961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4.
The local archive matches that hash. Live availability and the publisher's
current license page were not checked offline. The runtime version in the
accepted environment was vosk 0.3.44.

## Own-code license

TODO Daniil: no own-code LICENSE selected. No third-party license above
implicitly grants a license for this project's own code.
