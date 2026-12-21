# Windows parity review — 14 November 2026

The inspected Windows desktop session used Gufo recognition, translation, and cloned speech,
English to Mandarin, automatic speakers, an 8 s presentation delay, and RNNoise background
separation. This differs from the Mac's Hy direct-audio pipeline and its Apple audio adapters.
Only aggregate timing/events were inspected; participant audio and transcripts were not used.

The trace contained 376 source commits, 29 translation results, 14 target commits, and no
synthesis requests or playback starts. Several target commits explicitly awaited speaker
attribution. There were 348 canceled units. The session ended after a worker-loss event and
four translation failures, about 372 s after startup. These events establish failed output,
not a listening-quality comparison or the cause of the worker exit.

## Reproduced defects and changes

1. **Reference candidates lost before separation completes.** Gufo's speaker-only cloning
   uses actual tracker-labeled spans. The driver offered those spans before consuming the
   asynchronous separator output. A missing complete voice slice was rejected permanently,
   while the reference frontier advanced past it. The synthetic regression reproduces a
   3 s speaker reference being lost this way. The driver now retains at most 64 validated
   candidates for at most 3 s, offers them after separation catches up, and clears them on
   discontinuity. It still requires the entire isolated slice and the existing quality checks;
   it does not replace missing isolation with the mixed source.
2. **Stale speaker slots never released.** The Python tracker omitted the Mac's stale-slot
   recovery. It now mirrors `SpeakerTracking.swift`: with every slot occupied, a speaker
   heard in fewer than four segments and absent for over 30 s can release its slot.
   Speaker IDs remain monotonic, preserving prepared-voice identity. The Swift synthetic
   passing-speaker fixture and expected IDs are ported to Python, including disabled recovery.
3. **Canceled Gufo work still ran.** The recognition/translation worker ignored cancel
   messages, and the voice worker checked cancellation only after starting an HTTP speech
   request. Both now share a bounded queue that skips canceled queued jobs. Active speech
   still checks cancellation between received blocks. Completed/unknown cancellation IDs
   are discarded, and overload reports a correlated error instead of growing the queue.
   This does not preempt an already-running translation HTTP call.

## Remaining differences

- Gufo ASR provides no word timestamps. Estimated source spans affect speaker attribution
  and picture timing; passing the reducer's five golden traces cannot qualify this adapter.
- The desktop Gufo stack uses separate ASR and text translation models rather than the Mac's
  Hy speech translation. No model-quality equivalence is established.
- Gufo cloning currently lacks turn-fill pacing, per-line delivery, and a second synthesis
  lane. RNNoise separation and JPEG picture buffering also differ from the Mac backends.
- The inspected session's worker exit is not explained by the default trace. A further
  controlled run is needed to measure stability after these fixes.
- The changes require a new session. Real-device playback, cloned-voice quality, picture sync,
  and a Mac build remain separate checks; the regression tests use synthetic inputs.

## Authorized movie-feed checks

Two 60 s live checks used the user's playing movie, with the same Gufo / English-to-Mandarin /
8 s delay / RNNoise settings. Neither saved audio or transcripts. Both exited normally and
restored source volume, with no capture overflow, timestamp errors, or trace drops. Neither
produced a prepared voice or translated playback. The first detected no speakers; the second
detected one speaker but rejected three isolated references as too quiet. This is still a failed
translation experience despite the regression fixes.

Separate in-memory, un-ducked 12 s signal checks on the movie's mpv process observed no clipping
or capture overflow. The later passage had 409 voiced frames, three tracker labels, and one
speaker, so the input path can detect speech. The movie passages differed; these measurements
do not isolate whether the remaining problem is separator quality, gain during ducking, or
recognizer behavior. A volume probe over changing movie content is inconclusive because it
cannot distinguish content level changes from volume scaling.

The first translation check also emitted 64 zero-duration source units and 16 translation
failures. Gufo's untimed recognition can therefore overload translation with estimated clauses;
recognition quality and failure diagnostics need further controlled investigation. Changing
speaker thresholds or accepting quiet references without such evidence would not establish
speaker identity or Mac parity.

The second check emitted 133 zero-duration source units and 34 translation failures. Three
separate calls to the installed Gufo translation model with the same synthetic English sentence
all returned nonempty responses and a normal stop. That confirms basic model operation;
it does not explain the movie-path failures or establish translation quality. Default diagnostics
deliberately omit text, so the movie's actual recognized words were not inspected.

A final 45 s comparison used the installed faster-whisper large-v3 model on CPU (real word
timestamps), Gufo translation/cloning, and no background separation. It made four source commits
and received four translation results without translation errors, but three reference candidates
were rejected as unlabeled and no cloned voice was prepared. This is not a working replacement
configuration. The passages differed, so it is not a controlled recognition-quality comparison.
No desktop defaults were changed on the basis of these live checks.

## Validation

`python scripts/check.py` is the required Windows gate. It builds the native shim and runs
the manifest check, runtime tests, Swift golden comparisons, and harness integration.
Run it outside the restricted shell when Windows speech activation is blocked; use a fresh
pytest temporary directory if the default directory is inaccessible.

Completed gate: **308 runtime tests passed, 5 opt-in model tests skipped; 160 harness tests
passed, 1 skipped**. Manifest: 25 entries, 16 enabled, no problems. Native shim build passed.
`git diff --check` passed. The restricted-shell baseline initially failed to activate Windows
speech; running outside it also required a dedicated pytest directory because the default
temporary directory was inaccessible. No Mac build was run on this Windows host.

## Delayed-picture color follow-up

The Windows JPEG path converted captured BGRA to RGB before passing it to OpenCV's BGR
encoder, swapping red and blue in the displayed picture. It now encodes BGR and converts
to RGB after decoding for Pillow/Tk. A synthetic red/green/blue regression and the four
frame-queue tests pass. The interactive synthetic-window smoke also passes its new color
assertion (captured RGB 36/100/236 for the 36/99/235 background). No movie frames were saved.
The app was closed normally and reopened to load the correction.

## Missing-speech follow-up

The user's subsequent session still produced no speech: at inspection, 320 source commits,
308 zero-duration units, 82 translation errors, and no prepared voice or synthesis request.
The color fix had not addressed this failure.

A 60 s live test with timed CPU Whisper recognition, Gufo translation/cloning, one pinned
voice, and no background separation prepared a 3.6 s reference at source time 52.06 s. One
one-character translated unit produced 1.04 s of cloned audio, with both `play.start` and
`play.end` recorded. It was scheduled 11.302 s late relative to its 8 s slot. This establishes
that the synthesis/output route can play a unit; it is not successful movie dubbing or a
voice-quality result.

The Windows desktop previously forced `--speakers auto`, unlike the Mac's default of one
pinned voice. It now exposes the experimental multiple-speaker choice and defaults to a
single voice. AMD mode also offers timed CPU recognition (enabled by default), retaining
Gufo translation and cloning on the GPU. Its preflight checks only the models selected for
that combination. Untimed Gufo recognition remains selectable. The changes make the tested
configuration available in the app; the delayed first voice and live quality still need work.

The follow-up `python scripts/check.py` passed: **311 runtime tests, 5 skipped; 160 harness
tests, 1 skipped**. The desktop UI smoke and `git diff --check` also passed. The app was
reopened with timed recognition, one pinned voice, and background separation off, ready for
the user's next manual test. A source-language probe was inconclusive, so no language switch
was inferred from it.

## Existing Hy installation connected

The user's existing installation was outside A2A's cache. The supplied model directory holds
the same Q4 GGUF as the Mac path: 19,746,809,728 bytes, SHA-256
`350344d24911ab93fdaee8f9b78e6c06041bff942dc7bc578d8c78d185e4f281`.
The existing Vulkan llama.cpp checkout is clean at A2A's pinned revision
`e41ca4212f786815faa37606ee2e6fcf8611f9e4`. No model download or copy was needed.

A2A's own protocol-2 streaming worker was linked against those existing libraries. Build
support now includes the Ninja library locations, explicitly compiles MSVC sources as UTF-8
(the Hy prompts contain Chinese and special tokens), and offers `--source --reuse-build`
without fetching or modifying the external checkout. The worker's resampler self-test passes.

Explicit setup registration verifies the GGUF against the manifest once and invalidates the
registration if its metadata or recorded provenance changes. The desktop now exposes Hy,
selects it when configured, and passes `--asr audio --mt hy-local` with the registered paths.
Gufo still supplies the cloned voice on AMD; separate Whisper and Qwen text-translation models
are not loaded for this path.

On this AMD Radeon 8060S / 32 GB host, the isolated synthetic Hy probe loaded in 8.4 s, warmed
in 10.0 s, and returned a completed translation in 0.90 s. A subsequent synthetic pipeline test
loaded Hy in 6.9 s and warmed in 9.4 s with Gufo cloning also resident. It prepared the explicit
synthetic voice reference in 0.14 s and scheduled the phrase 14 ms after its 8 s slot, with no
runtime failure or underrun. A later warm-up was 0.8 s. These are synthetic plumbing/timing
results, not a movie-quality or speaker-identity comparison.

The attempted live movie test stopped before capture because mpv was no longer running.
The next movie check therefore requires the user to resume playback. No movie audio or frames
were recorded by these checks.

Hy integration verification: `python scripts/check.py` passed **317 runtime tests, 5 skipped;
160 harness tests, 1 skipped**. The updated desktop smoke passed with Hy configured, and
`git diff --check` passed. The reopened app selects the verified direct-audio Hy installation;
the Qwen text path remains an explicit fallback. The Mac build was not rerun on this host.
