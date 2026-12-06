# Parakeet Ultra on Intel AI Boost

Local speech transcription with Moondream Parakeet Ultra (600M) and Intel's OpenVINO NPU plugin. The default `NPU` device runs the FastConformer encoder, LSTM prediction network, and token-and-duration joiner directly on Intel AI Boost. The runner checks the execution device of every compiled graph. Audio decoding, log-mel extraction, greedy decoder control flow, and detokenization run on the host.

For push-to-talk dictation, see the [OneScribe Rust desktop app](desktop/README.md).

The runner reads Moondream's official checkpoint and quantizes linear and pointwise weights to symmetric per-output-channel INT8. It folds the relative-position projections ahead of inference. The resulting graphs use OpenVINO's compressed-weight representation. GGUF Q8_0 uses a different, block-scaled format.

## Run on this machine

The workspace contains the Python environment and two local NPU builds: the original INT8 build and the speech-calibrated INT8 variant.

```powershell
./.venv/Scripts/python.exe parakeet_npu.py devices
./.venv/Scripts/python.exe parakeet_npu.py transcribe artifacts/jfk.wav
./.venv/Scripts/python.exe parakeet_npu.py benchmark artifacts/jfk.wav --buckets 1120 --warmup 3 --runs 15 --devices NPU CPU GPU
```

Replace `artifacts\jfk.wav` with a WAV, FLAC, or other format supported by libsndfile. The runner averages stereo channels and resamples to 16 kHz. It selects the smallest compiled input size that fits each chunk and caches compiled graphs in `models/cache`. A new input size can take tens of seconds to compile on first use. Warm benchmarks exclude the compilation and audio-file loading and include log-mel extraction, encoder inference, decoding, and detokenization.

The runner limits chunks to 30 seconds and seeks a quiet cut near each chunk boundary. It returns plain text. Moondream's Photon runtime also provides learned voice-activity segmentation and timestamps.

## Speech-calibrated INT8 variant

The calibrated weights live in `models/int8-calibrated/weights.safetensors`. This variant uses 24 FLEURS recordings to fit INT8 scales for the channels that carry more speech signal. It folds the input rescaling into the existing normalization weights and computes the fixed relative-position projections from the original weights. The large linear operators retain per-row INT8 weight compression.

```powershell
./.venv/Scripts/python.exe parakeet_npu.py transcribe artifacts/jfk.wav --weights models/int8-calibrated/weights.safetensors
```

The original inference path uses the command without `--weights` and keeps its compiled graphs in `models/cache`. The calibrated variant uses a separate cache next to its weight file. Both use the pinned original checkpoint for the remaining model parameters and tokenizer.

On the 11-second benchmark clip, the calibrated variant took 66.86 ms median and 69.56 ms at the 90th percentile, compared with 68.66 ms and 71.45 ms for the original NPU build. The test alternated execution order over 25 warm runs per build. Every model graph reported `NPU.0`.

Across nine interleaved multilingual clips, the median of the per-clip medians was 67.33 ms calibrated and 70.73 ms original. In the separate runs over all 96 held-out clips, median latency was 76.87 ms calibrated and 75.21 ms original.

| Speech test | Original NPU | Calibrated NPU | Ultra Q8_0 GGUF |
| --- | ---: | ---: | ---: |
| 73 clean LibriSpeech clips | 4.00% WER | 4.17% WER | 3.91% WER |
| Same clips with synthetic noise at 10 dB SNR | 6.17% WER | 6.00% WER | 5.91% WER |
| 96 held-out FLEURS clips, English, German, and Spanish | 3.60% WER | 3.55% WER | 3.60% WER |

Both NPU builds made 117 word errors across the two English conditions. On the held-out multilingual clips, calibration saved one word error. These tests cover short recordings with written references.

The Q8_0 figures are historical comparison results. The local model files and compiled caches are for the two NPU builds.

## Benchmark on Core Ultra 5 228V

The laptop was plugged in. All devices used the same INT8 weights, 1,120-frame encoder input, and 16-frame joiner lookahead. All 15 timed runs per device returned the same transcript of the 11-second [whisper.cpp speech sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav).

| OpenVINO device | Median latency | Audio seconds per second |
| --- | ---: | ---: |
| Intel AI Boost NPU | 67.34 ms | 163.36× |
| Intel Core Ultra 5 228V CPU | 263.01 ms | 41.82× |
| Intel Arc 130V integrated GPU | 62.25 ms | 176.72× |

The NPU was 3.91× faster than the CPU. The integrated GPU led by 5.09 ms on this clip. The NPU encoder took 39.98 ms warm and about 38 seconds on its initial compilation at this input size.

## Set up another Windows machine

Use 64-bit Python 3.13, OpenVINO 2026.5, and a working Intel AI Boost driver. The laptop tested here has driver 32.0.100.4724.

```powershell
py -3.13 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe parakeet_npu.py download
./.venv/Scripts/python.exe parakeet_npu.py devices
```

The downloader pins the official checkpoint, licensed under CC BY 4.0. [Moondream's checkpoint](https://huggingface.co/moondream/parakeet-ultra/tree/73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b)

Intel documents the OpenVINO device and compiler settings. [OpenVINO NPU documentation](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
