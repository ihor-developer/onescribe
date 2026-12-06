# OneScribe desktop dictation

OneScribe is a small Rust desktop app for dictating into the app you’re already using. It runs in the background so you can start recording without opening its main window. Keeping the model loaded is optional.

## In scope

- **Transcribe** has one record button. A small recording pop-up appears immediately. Releasing the push-to-talk shortcut or clicking the record button again ends the recording and starts transcription.
- **Text delivery** uses the text field that had focus when you started dictating. If that field is no longer a safe paste target, the app copies the transcript and shows a brief confirmation.
- **Settings** lists the backend first and the models available for it second. The first backend is Intel NPU, with the calibrated and original INT8 Parakeet Ultra models already in this workspace. The **Keep model loaded** checkbox controls whether the selected model stays in memory between recordings.
- **Shortcut** defaults to **F9**. In Settings, press the new key or key combination to change it. Save the choice across restarts and keep the previous binding if the new one cannot be registered.
- **Background operation** keeps the shortcut available when the main window is closed, regardless of the model setting. The app captures microphone audio during recording and transcribes locally.
- **Platform support** uses a shared native Rust UI. Windows is the first platform to verify against the existing Intel NPU. The NPU, system shortcut, tray, and paste behavior can use platform-specific code.

## Design

A global push-to-talk shortcut opens a recording indicator without moving focus. A click on the record button in the Transcribe screen starts or stops recording. The app remembers the original target and checks it again before pasting. It copies if focus moved or if there was no suitable target.

The UI stays responsive during recording, model loading, and transcription. With **Keep model loaded** enabled, a background worker preloads the selected model and the inputs needed for typical dictation. Existing encoder cache files are roughly 600–700 MB each on disk, so measure working memory before deciding how many input sizes to keep warm. With the option disabled, loading starts as soon as recording starts, so it can overlap speech. The app releases model memory after transcription.

Use the existing graph builder to serialize the exact graphs into OpenVINO model assets offline. The app calls OpenVINO through its native C API and handles capture, audio processing, decoding, and text delivery in Rust. The app itself needs no Python process or browser. Load the serialized graphs through the documented cache API so loading does not depend on the names or format of previous benchmark cache files. [OpenVINO serialization](https://docs.openvino.ai/2026/api/ie_python_api/_autosummary/openvino.serialize.html) · [OpenVINO model caching](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/optimizing-latency/model-caching-overview.html)

## Implementation order

1. Prepare both variants, then verify Rust transcription on the NPU against existing audio and reference transcripts. Measure cached load time, warm inference time, and memory use.
2. Wire up recording, focus-aware paste, clipboard fallback, the tray, and the changeable shortcut on Windows. Keep operating-system integrations behind the shared Rust UI.
3. Connect the two screens and model retention settings to the runtime. Check the complete release-to-text path and document how to launch the app locally.

## Verification

- Test hold and release with F9 and a rebound shortcut, including after a restart. Test click and click again, paste into a focused text field, and clipboard fallback after changing focus.
- Switch between both models, toggle memory retention, close the main window, and verify that the shortcut still works. Confirm that quitting stops the shortcut and microphone capture.
- Verify that the encoder, prediction network, and joiner execute on `NPU.0`. On the same recordings, compare each Rust transcript with its existing NPU reference and measure shortcut-to-recording and stop-to-paste latency with the model warm and cold.
