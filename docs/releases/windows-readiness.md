# Windows release review

20–21 December 2026 · Windows 11 x64 · Development preview

**Hold commercial release.** Start qualification with one selected app, Mandarin to English,
Whisper plus Qwen on a CUDA GPU, and either captions or a Windows system voice. This is a
proposed first test configuration. It avoids dependency on a learned speaker profile. It still needs
model approval, verified deployment, live timing, translation quality and volume recovery.
Keep Hy, cloned voices, multi-speaker dialogue, delayed picture and RNNoise in the
research track while their separate acceptance work continues.

## What the user hears

```mermaid
flowchart TD
    setup["Explicit setup and manifest checks"] --> local["Installed files"]
    app["Choose app or system mix"] --> ui["Desktop control and preflight"]
    local --> ui
    ui --> workers["Start and warm local workers"]
    workers --> tap["WASAPI loopback and shared C rings"]
    tap --> original["Original audio bus"]
    tap --> driver["Driver, VAD and optional speaker tracker"]
    driver --> whisper["Whisper partials and finals"]
    whisper --> commit["Source commit policy"]
    commit --> mt["Qwen text translation"]
    driver --> hy["Hy streaming audio, research"]
    mt --> target["Validate and commit target"]
    hy --> target
    target --> captions["In-memory captions"]
    target --> voice["System voice or consented research clone"]
    voice --> gate["Playout gate and optional picture slots"]
    gate --> mixer["C mixer and WASAPI render"]
    original --> mixer
    tap -. optional .-> bed["RNNoise delayed bed"]
    bed --> mixer
    ui -. selected window .-> video["In-memory JPEG delay on the same clock"]
    ui --> stop["Stop, release capture and restore app volume"]
```

Captions mode leaves source volume unchanged. Voice mode lowers the selected audio
sessions and compensates capture gain. The app can therefore leave a source quiet
if recovery fails. The [Windows architecture decision](../adr/0007-portable-runtime-experiment.md)
explains the journal, guard and thread boundaries. The [picture decision](../adr/0012-delayed-picture-sync.md)
explains intentional delay. Separate that delay from unplanned lateness.

## Assessment of the eight suggestions

| Area | Evidence and decision |
| --- | --- |
| 1. Latency | **Confirmed.** In the [November RTX 4090 runs](../../runtime/README.md#measured-on-the-reference-windows-machine), median onset was 3.0 s for system speech and 8.3 s for live cloning. The latter also reordered a line. [Whisper](../../runtime/a2a_runtime/workers/speech.py) already re-decodes partials. Fluent mode can translate committed clauses while speech continues. [Hy](../../runtime/a2a_runtime/workers/hy.py) accepts incremental audio. Measure commit delay, model queues, reference readiness and playout separately. Speculative decoding needs a measured decoding bottleneck. A phrase cache risks reusing the wrong context, glossary or language and retaining participant text. |
| 2. Efficiency | **Partly addressed.** The [manifest](../../models/manifest.yaml) already pins a 19,746,809,728-byte Q4_K_M Hy GGUF. The smaller Qwen 4B text path has CTranslate2 conversions. [Worker sizing](../../runtime/a2a_runtime/workers/speech_worker.py) can use int8 or CPU at startup. Switching models during speech would require a defined boundary and handling of queued work. Benchmark smaller complete pipelines on the minimum PC first. HY-MT 1.5 is separately restricted by repository policy, including as a distillation teacher. |
| 3. Developer experience | **Partly addressed.** The [portable CLI](../../runtime/a2a_runtime/cli.py), [live demo](../../runtime/a2a_runtime/tools/live_demo.py), and desktop already exist. The new [one-command check](../../runtime/README.md#quick-test-without-audio-capture-or-models) provides a demo without capture. Use the desktop for real-device demonstrations. A web service would introduce a separate audio and access boundary. |
| 4. Documentation | **Mixed.** [Architecture decisions](../adr/) already explain why the project uses committed speech, bounded queues and separate workers. The diagram above and [desktop walkthrough](../../runtime/README.md#desktop-preview) cover the Windows route. |
| 5. Reliability | **Confirmed gaps.** Existing [replay tests](../../harness/tests/test_runner.py), [Perfetto export](../../harness/trace2perfetto.py) and [live checks](../../harness/a2a_harness/live_check.py) cover mechanics. The new session check detects missing output and reports stage timings. Three synthetic Qwen probes check selected details. Broader evaluation needs independent alignment, bilingual review and noisy, overlapping and mixed-language fixtures. |
| 6. User experience | **Partly addressed.** The desktop now shows input peak, clipping risk and mixer starts. The [speaker tracker](../../runtime/a2a_runtime/models/speaker_tracking.py) exists. A name-free speaker timeline and intelligibility measures remain open. Duck compensation and voice level matching serve different purposes from automatic gain control. Test for clipping, pumping, music and changed speaker identification before adding gain control. |
| 7. Privacy | **Confirmed gaps.** Stop already existed inside a scrolling page. Scope and Stop now stay visible, setup is separate, and a missing source clears selection. System audio and cloning prompt for confirmation each session. This does not verify participant consent. The desktop requests no source WAV or transcript trace. The [trace writer](../../runtime/a2a_runtime/trace_writer.py) and recovery journal are operational records. Define retention, consent evidence, access and deletion before adding any audit store. |
| 8. Parity | **Confirmed gaps.** The [Windows workflow](../../.github/workflows/build-windows-release.yml) was manual. It now runs on pull requests and main pushes. A pushed version tag also packages and publishes a prerelease. Five shared goldens cover a subset of policy. [Windows findings](../../reports/week2/windows-parity-review.md) include sessions with zero translated playback, missing word timestamps on Gufo and distinct picture, separation and voice backends. |

## Evidence from this review

- Windows 11 build 26300. `python scripts/check.py --models` built the native shim and
  checked 25 manifest entries, with 16 enabled and zero problems. The run passed 345
  deterministic runtime tests, five installed-model tests and 166 harness tests.
  Model tests run separately from the deterministic pass. The model tests included
  prompt-level checks of a meeting date, a budget change and negation. They do not
  measure spontaneous speech or listener comprehension. The separate session-check
  suite also covers a speaker whose first line plays out of order while waiting for a voice.
- On a Ryzen AI Max+ 395 with no CUDA device, a two-second synthetic clip took 5.6–5.7 s
  per Whisper large-v3 decode on 16 threads. Four threads took about 11 s. Using 24 or
  32 threads gave no improvement over 16. Whisper now uses the CPU warm-up time to
  space partial decodes 1–4 s apart and queues a final as soon as speech ends. The
  translation worker can now load the 4.0 GB CTranslate2 int8 Qwen conversion without first
  installing the 8.3 GB bfloat16 conversion. The original verified checkpoint remains
  necessary for tokenization. The three Qwen detail checks passed with stored int8.
- **CPU replay failed.** The main check skips the two [Windows speech replays](../../runtime/README.md#check-translation-with-windows-speech)
  on this PC because there is no zh-CN Windows voice. Both were run separately with
  the same three-phrase synthetic Mandarin WAV. Whisper plus Qwen on CPU timed out
  after 180 s on the unconverted PyTorch path without starting playback. Stored int8
  passed the isolated translation tests, but the first paced run with one-second
  partial decodes reached the 12 s tail limit without starting playback. With adaptive
  partials, the first commit came 9.52 s into replay. Translation took another 4.92 s.
  The mixer started at 14.50 s and finished one phrase. The second commit was canceled
  at shutdown. Recognition was still pending at the limit. Do not advertise live CPU
  support on this machine. The same test needs to pass on the proposed CUDA machines.
- **Hy replay passed** with the desktop playback options and an installed English voice.
  The initial file replay omitted the desktop playback arguments. With the CLI's 4 s
  source-lag limit, the first unit expired while awaiting translation and only two
  of three units played. The test now shares the desktop's existing 8 s allowance and
  requires every unit to finish in order. All three finished on the rerun with no
  cancellation or underrun. Commit to mixer start was approximately 520, 239 and
  519 ms. Worker timings also changed between runs. The comparison cannot separate
  the effect of the lag budget from warm-up or load. Neither run used WASAPI capture.
- Both `uv run --project harness python -m a2a_harness.session_check` and the same command
  with `--captions-only` produced four synthetic translations. Voice mode completed all
  four plays. Captions mode issued zero synthesis requests. The clock and models were simulated.
- `uv run --project runtime python -m a2a_runtime.ui --smoke` exercised the controls
  in a 640 × 480 window with no capture or inference. The fake Windows tests cover source
  replacement, shutdown ordering, paused input and a device statistics failure.
- A local microbenchmark initialized each history with 35 s of mono float32 samples at
  48 kHz, appended four more seconds, then checked all samples for equality. Median time
  per append over five runs fell from 1,094 to 1.0 µs for 480 samples and from 1,016
  to 1.6 µs for 960 samples. This isolates copying on the driver thread. It cannot
  establish a corresponding improvement in speech onset.

## What would change the decision

| Priority | Evidence still needed |
| --- | --- |
| Before a customer pilot | Approve the exact product model set and redistribution terms, including dependencies and converted artifacts. The manifest has verified entries but no qualified models. Test an offline clean installation with no model cache, explicit setup, missing target voices and offline restart. Verify worker and model integrity before launch. |
| Before relying on audio takeover | Run the [plan's lifecycle exercises](../../IMPLEMENTATION_PLAN.md) on Windows with a synthetic player. Cover 50 start/stop and forced-exit cycles, device unplug, default-device changes, sleep, source relaunch, manual volume changes and concurrent hosts. Require restored levels, no new capture after Stop, no wrong-app ducking and no stranded worker. Inspect ambiguous recovery records separately. |
| Before promising live latency | Test a 60-minute concurrent workload on each supported CPU/GPU and driver. Apply the plan's warm targets of median ≤2 s, p95 ≤4 s and ≥95% aligned finished coverage, with no growing backlog. Report cold start, time to first usable speech, dropped lines and worst gaps separately. For delayed picture report slot lateness and measured A/V skew. |
| Before claiming translation or speaker quality | Run a frozen, consented evaluation set with critical errors for negation, names, numbers, omissions and speaker swaps. Keep development and holdout fixtures separate. For cloning, complete the plan's held-out Match-5 study with the ≥90% release target. System voices cannot qualify speaker identity. |
| Before public distribution | Test signed build and installer provenance, dependency notices, updates, rollback, uninstall, model removal and recovery after interrupted installation. Review diagnostics, consent UX and data retention. Exercise the hosted workflow from a clean commit and repeat device tests on the packaged build. |

The current [archive builder](../../scripts/package_windows_release.py) requires a clean
checkout and includes tracked source plus a compiled DLL. Release checks must include
the new modules and tests in that checkout. No archive was published during this review.
