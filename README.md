# NLP homework 3: publication candidate

This is an offline-reviewed source package, not a publication or a new experiment.
The accepted experiment is represented by metrics-summary.json only. Its figures
were copied from the accepted results file, not recomputed during packaging.

## Accepted result and limits

Accuracy is 92.0 percent on 600 synthetic held-out voice clips. The corresponding
clean-text accuracy is 94.1667 percent. See metrics-summary.json for confidence
intervals, macro F1, WER/CER and validation-only decisions.
Speech is synthetic. Real Telegram voice messages have not been validated.
RuReviews labels are automatic ratings; only one product domain, women's clothing,
is covered. Short-review selection also limits generalization.

## Offline package tests

Use an existing Python environment, without installing or downloading anything:

```sh
python -B tests/test_package.py
python -B tools/check_package.py .
```

The tests use invented fixtures and an injected downloader. They do not train,
synthesize speech, run ASR or evaluate the real test split. Historical private
experiment checks are under tools; they require locally generated artifacts and
are not part of the fixture test command.

Without --reference, check_package audits inventory, hashes, paths and contact
patterns only. Full comparison with accepted reviews and transcripts requires
explicit reference files, kept outside the publication candidate:

```sh
python -B tools/check_package.py . --reference reference-copy/splits.jsonl --reference reference-copy/audio-manifest.jsonl
```

The full reference audit is recorded outside this candidate in the task handoff.
Short reference values use whole-line or decoded-literal matching. The only
exception is the unchanged Unicode normalization replacement, verified by both
source-byte and AST hashes and listed by file and line in the audit output.

## Public inputs, only on an explicitly authorized network run

Input locations come from NLP_HW3_DATA; by default inputs is adjacent to this
code. Python child processes use sys.executable. ffmpeg and ffprobe use PATH,
optionally NLP_HW3_FFMPEG and NLP_HW3_FFPROBE.

```sh
python -B tools/fetch_inputs.py
```

SOURCES in tools/fetch_inputs.py records public URLs and SHA-256 for the raw CSV, both
voice models, their JSON configurations and model cards, and the Vosk archive.
Every file is checked before installation. Any SHA mismatch stops retrieval;
existing inputs are not replaced. Archive paths and symlinks are checked.
The corrected filter runs after all downloads validate. Its output must be
4d53f32b9e7d77fce73dad248ba8058e01c8acbf8aaf242149ee90bfe8a4ce60.
The raw CSV must be
db226708d966a1506560136ef85b33ea326eaf6119465d4b1edb5bf9395330fd.
Live availability of these URLs was not tested in this offline preparation.
No download was made by this task.

## Reproducibility boundary

The filtering bytes are checked strictly against the expected hash, using the
unchanged selection rules and baseline Python 3.12.13. The digest is calculated
after closing the output file. A runtime difference that changes the filtered
bytes is a failure, not permission to update the expected hash.

Audio bytes, recognition outputs, learned models and metrics are not promised
to reproduce byte for byte. They depend on Piper, Vosk, ffmpeg and the platform.
Python distributions are pinned in requirements.txt, including piper-tts 1.8.0
and vosk 0.3.44. The accepted external ffmpeg was 9.0.2; ffmpeg, ffprobe, their
codec builds and the bb CLI are not pinned or supplied by requirements.txt.
Resource monitoring assumes macOS ru_maxrss byte units and a Unix process API.
run.py additionally uses bb ballast. Path portability is not a Windows or
arbitrary-platform compatibility claim.

A full new experiment was neither run nor promised by this task. run.py keeps
the accepted model configuration, feature settings, seed, split and validation
selection rules. Local human PII review is still required: private attestations
are not distributed. If recreating derived data, review the generated sample
and place its attestation and digest list under inputs/review (or the matching
NLP_HW3_DATA root). Do not bypass that gate.

## Publication contents and license decision

PUBLISH-MANIFEST.txt is the complete allowlist with file digests. It excludes
only itself, since a digest cannot recursively include its own final value.
Its own SHA is recorded outside the candidate in the task handoff.
No reviews, transcripts, predictions, split files, sample IDs, audio, model
weights, archives, execution logs, credentials or git metadata are distributed.

No LICENSE for this project's own code has been selected.
TODO Daniil: choose the project's code license before publication.
THIRD-PARTY.md separates third-party provenance and unresolved model licensing.
No publication, remote, push, invitation, submission or shared-table write is
authorized or performed by this candidate.
