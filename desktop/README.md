# OneScribe desktop

OneScribe runs local dictation with either of this workspace's INT8 Parakeet Ultra models on Intel AI Boost. The desktop app uses Rust, a native egui window, and the OpenVINO C runtime. UI code is shared across desktop platforms. The NPU and Windows desktop integration are available on Windows.

## Run on this machine

Open [onescribe.exe](target/release/onescribe.exe), or build and run it from the workspace root.

```powershell
cargo run --release --manifest-path desktop/Cargo.toml
```

Focus a text field in another app. Hold **F9** to record and release to transcribe. OneScribe pastes if the original field is still focused and available. Otherwise, it copies the text. The transcript stays on the clipboard after either action. The button in **Transcribe** also starts and stops a recording, with clipboard delivery while the OneScribe window has focus.

**Settings** lets you select the NPU model, change the shortcut, and turn **Keep model loaded** on or off. Calibrated INT8 and preloading are enabled by default. Close the window to keep OneScribe in the tray. Click the tray icon to reopen it, or right-click and choose **Quit** to stop the background app.

**Microphone** shows the input OneScribe will use. **Automatic** follows the Windows default and prefers a separate microphone when the default uses Bluetooth hands-free. You can choose a microphone explicitly. OneScribe opens the microphone for each recording and releases it before transcribing. Model preloading is independent of audio capture.

## Model files

The prepared graphs are under `models/desktop`. The app uses that folder, the original tokenizer, and the OpenVINO native DLLs from the existing workspace. The same models are used by the original Python runner. The desktop app launches no Python process.

To prepare the graphs and device cache on a fresh setup, first follow the [workspace setup](../README.md), then run the offline exporter once. Preparing a previously unseen cache can take tens of seconds per encoder.

```powershell
.\.venv\Scripts\python.exe desktop\prepare_models.py
```

Set `ONESCRIBE_ROOT` to point the executable at a moved workspace and `ONESCRIBE_OPENVINO` to use a standalone OpenVINO 2026.5 native runtime directory. On Windows, preferences are saved in `%LOCALAPPDATA%\OneScribe\settings.json`.

The app preloads two encoder sizes for typical dictation. It loads a larger cached encoder on demand for clips over 11.2 seconds. Recordings over 30 seconds are split near quiet points.

## Benchmark

```powershell
cargo run --release --manifest-path desktop/Cargo.toml --example benchmark -- artifacts/jfk.wav calibrated
cargo run --release --manifest-path desktop/Cargo.toml --example benchmark -- artifacts/jfk.wav original
```

The benchmark prints the device for each graph, cached load time, first transcription latency, warm latency, and the transcript.

On this machine, 25 warm runs of the 11-second JFK sample gave these results. Both variants matched the existing JFK transcript, and every graph reported `NPU.0`.

| Model | Cached load | Median transcription | p90 | Realtime |
| --- | ---: | ---: | ---: | ---: |
| Calibrated INT8 | 376 ms | 56.09 ms | 58.16 ms | 196.12× |
| Original INT8 | 348 ms | 57.78 ms | 59.45 ms | 190.37× |

These are model measurements from saved audio. They exclude microphone capture and paste. In a separate Windows test, the shortcut worked while the main window was closed. Text reached the original test field, and changing focus sent the transcript to the clipboard.

Both variants also matched the existing English, German, and Spanish NPU transcripts for three checked FLEURS recordings. The Spanish clip was 15.12 seconds and used the on-demand encoder. A 48 kHz copy of the JFK recording produced the same transcript after Rust resampling.
