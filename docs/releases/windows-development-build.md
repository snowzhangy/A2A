# Windows 11 development build

The Windows 11 x64 archive contains the experimental portable desktop runtime, its
source, `A2A-Windows.bat`, and a compiled WASAPI/shared-mixer library at
`.local/native/windows/a2a_rt.dll`. `BUILD-INFO.json` records the source commit and
native library hash. It is a Python desktop preview, not a standalone `.exe` installer.

Extract the whole archive into a writable folder. Install Python 3.12 or 3.13 and uv,
then open PowerShell in the extracted A2A directory:

```powershell
uv sync --project runtime --locked --extra gpu --extra video
uv sync --project runtime/separator --locked
```

The prebuilt DLL removes the need to compile the audio host. It requires the x64
[Microsoft Visual C++ runtime](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).
A supported AMD GPU with a separately installed Gufo, or an NVIDIA GPU, is recommended; the CPU path is much slower. Model downloads and the
translation-model conversion are separate setup steps. See `runtime/README.md` in
the extracted folder. The archive excludes model weights.

After setup, double-click `A2A-Windows.bat`. The window opens with **Original voices**, which
downloads a research-only voice model. For a smaller first setup choose **System voice** or
**Captions only**. Then press **Set up models** to review and approve any missing downloads. When setup finishes,
select a playing app and press **Start translation**. **System audio** captures other apps
too and lowers their volume during voice playback. Use voice matching only with consenting
speakers. The capture indicator and **Stop** stay visible while scrolling.
If a source remains quiet after an interrupted run, follow the recovery instructions
in `runtime/README.md`.

Pull requests, pushes to main and manual builds check the DLL, runtime, replay harness
and synthetic desktop controls on Windows. Manual builds package the archive.
A pushed `v*` tag that matches `VERSION` packages it and publishes a prerelease with the notes in
`docs/releases/<tag>.md`.
Installed Windows voices/Chinese word data, real model
inference, devices, capture permissions, crash recovery and A/V quality require
interactive Windows 11 qualification. This preview does not claim Mac production parity.
