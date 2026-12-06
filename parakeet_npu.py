"""Local Parakeet Ultra transcription and matched OpenVINO device benchmarks."""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import soundfile as sf
from safetensors import safe_open
from scipy.fft import rfft
from scipy.signal import resample_poly
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from ultra_graph import Graphs, i32


ROOT = Path(__file__).resolve().parent
REPO = "moondream/parakeet-ultra"
REVISION = "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b"
CHECKPOINT = ROOT / "models" / "source"
CACHE = ROOT / "models" / "cache"
RATE = 16000
HOP = 160
BUCKETS = (128, 256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072)
FFT = 512
WINDOW = np.pad(np.hanning(400).astype(np.float32), (56, 56))


def mel_filters():
    # Slaney's linear scale below 1 kHz and logarithmic scale above it.
    step = 200 / 3
    log_step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log((RATE / 2) / 1000) / log_step, 130)
    hz = np.where(mel < 15, mel * step, 1000 * np.exp((mel - 15) * log_step))
    freqs = np.fft.rfftfreq(FFT, 1 / RATE)
    down = (freqs - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    up = (hz[2:, None] - freqs) / (hz[2:] - hz[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(down, up)) * (2 / (hz[2:] - hz[:-2]))[:, None]
    return csr_matrix(filters.astype(np.float32))


MEL = mel_filters()


def extract_features(audio):
    preemphasis = audio.copy()
    preemphasis[1:] -= np.float32(0.97) * audio[:-1]
    padded = np.pad(preemphasis, (FFT // 2, FFT // 2))
    count = max(1, len(audio) // HOP)
    windows = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP][:count]
    spectrum = rfft(windows * WINDOW)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    features = np.log((MEL @ power.T).T + np.float32(2 ** -24))
    std = features.std(axis=0, ddof=1) if count > 1 else np.float32(0)
    return (features - features.mean(axis=0)) / (std + np.float32(1e-5))


def load_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError(f"{path} contains no audio")
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio


def audio_chunks(audio, limit):
    start = 0
    search = min(RATE, limit // 4)
    window = min(1280, search // 2)
    while len(audio) - start > limit:
        latest = start + limit
        tail = audio[latest - search:latest]
        frames = np.lib.stride_tricks.sliding_window_view(tail, window)[::HOP]
        energy = np.sum(frames ** 2, axis=1)
        quietest = len(energy) - 1 - int(np.argmin(energy[::-1]))
        end = latest - search + quietest * HOP + window // 2
        yield audio[start:end]
        start = end
    yield audio[start:]


class Transcriber:
    def __init__(self, checkpoint, device, args):
        self.config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.weights = safe_open(checkpoint / "model.safetensors", framework="np")
        packed_path = getattr(args, "weights", None)
        self.packed = safe_open(packed_path, framework="np") if packed_path else None
        if self.packed and (self.packed.metadata() or {}).get("format") != "parakeet-ultra-int8-v2":
            raise ValueError(f"{packed_path} is not a packed Parakeet Ultra weight file")
        self.graphs = Graphs(self.weights, self.config, quantized=not args.fp32, packed=self.packed)
        self.core = ov.Core()
        self.device = device
        self.cache = args.cache
        if self.cache is None and packed_path:
            self.cache = packed_path.parent / "cache"
        self.lookahead = args.lookahead
        self.turbo = args.turbo
        self.dynamic_quant = args.dynamic_quant
        self.compiler_optimization = args.compiler_optimization
        self.buckets = args.buckets
        self.max_samples = min(30 * RATE, self.buckets[-1] * HOP)
        self.models = {}
        self.devices = {}
        if device not in self.core.available_devices:
            raise RuntimeError(f"{device} unavailable. OpenVINO found {self.core.available_devices}")

    def compile(self, name, build):
        if name in self.models:
            return self.models[name]
        start = time.perf_counter()
        options = {"PERFORMANCE_HINT": "LATENCY"}
        if self.device == "NPU":
            compiler = f"optimization-level={self.compiler_optimization} performance-hint-override=latency"
            options.update({
                "NPU_COMPILATION_MODE_PARAMS": compiler,
                "NPU_TURBO": self.turbo,
                "NPU_COMPILER_DYNAMIC_QUANTIZATION": self.dynamic_quant,
            })
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
            options["CACHE_DIR"] = str(self.cache)
        model = self.core.compile_model(build(), self.device, options)
        devices = model.get_property("EXECUTION_DEVICES")
        if not devices or any(d.partition(".")[0] != self.device for d in devices):
            raise RuntimeError(f"{name} requested {self.device} but OpenVINO selected {devices}")
        self.devices[name] = devices
        self.models[name] = model.create_infer_request()
        print(f"{name} on {', '.join(devices)} ready in {time.perf_counter() - start:.2f}s", file=sys.stderr)
        return self.models[name]

    def encode(self, features):
        frames, mels = features.shape
        bucket = next(b for b in self.buckets if frames <= b)
        encoder = self.compile(f"encoder ({bucket} frames)", lambda: self.graphs.encoder(bucket))
        inputs = np.zeros((1, bucket, mels), dtype=np.float32)
        inputs[0, :frames] = features
        return encoder.infer([inputs, i32([frames])], share_inputs=True, share_outputs=True)[0][0]

    def decode(self, encoding):
        predict_join = self.compile("prediction + joiner", lambda: self.graphs.predict_and_join(self.lookahead))
        join = self.compile("joiner", lambda: self.graphs.joiner(self.lookahead))
        blank = self.config["blank_token_id"]
        width = self.config["decoder_hidden_size"]
        limit = self.config["max_symbols_per_step"]
        durations = self.config["durations"]
        states = np.zeros((2, 2 * self.config["num_decoder_layers"], width), dtype=np.float32)
        current_state = 0
        pending = blank
        decoder_input = i32([0])
        prediction = np.empty((1, width), dtype=np.float32)
        padded = np.pad(encoding, ((0, self.lookahead - 1), (0, 0)))
        tokens = []
        cursor = repeats = 0
        while cursor < len(encoding):
            end = cursor + self.lookahead
            frames = padded[cursor:end]
            # The prediction stays valid across blank frames. Fuse a new
            # prediction with the first join whenever the token changes.
            if pending is None:
                choices = join.infer([frames, prediction], share_inputs=True, share_outputs=True)[0]
            else:
                decoder_input[0] = pending
                result = predict_join.infer(
                    [frames, decoder_input, states[current_state]], share_inputs=True, share_outputs=True
                )
                choices = result[0]
                np.copyto(prediction, result[1])
                current_state = 1 - current_state
                np.copyto(states[current_state], result[2])
                pending = None
            start = cursor
            while cursor < min(end, len(encoding)):
                token, duration_index = map(int, choices[cursor - start])
                duration = durations[duration_index]
                if token == blank:
                    cursor += max(duration, 1)
                    repeats = 0
                    continue
                tokens.append(token)
                repeats += 1
                if duration or repeats >= limit:
                    cursor += max(duration, 1)
                    repeats = 0
                pending = token
                break
        return self.tokenizer.decode(tokens).strip()

    def transcribe(self, audio):
        timings = {"features": 0.0, "encoder": 0.0, "decoder": 0.0}
        parts = []
        prep_start = time.perf_counter()
        for chunk in audio_chunks(audio, self.max_samples):
            features = extract_features(chunk)
            encoded_start = time.perf_counter()
            encoding = self.encode(features)[:(len(features) + 7) // 8]
            decoded_start = time.perf_counter()
            parts.append(self.decode(encoding))
            finished = time.perf_counter()
            timings["features"] += encoded_start - prep_start
            timings["encoder"] += decoded_start - encoded_start
            timings["decoder"] += finished - decoded_start
            prep_start = finished
        return " ".join(filter(None, parts)), timings


def benchmark(args, audio):
    results = {}
    seconds = len(audio) / RATE
    for device in args.devices:
        runner = Transcriber(args.model, device, args)
        for _ in range(args.warmup):
            runner.transcribe(audio)
        runs = [runner.transcribe(audio) for _ in range(args.runs)]
        components = [timings for _, timings in runs]
        totals = [sum(timings.values()) for timings in components]
        results[device] = {
            "median_ms": round(statistics.median(totals) * 1000, 2),
            "rtfx": round(seconds / statistics.median(totals), 2),
            "min_ms": round(min(totals) * 1000, 2),
            "max_ms": round(max(totals) * 1000, 2),
            "stages_ms": {
                name: round(statistics.median(t[name] for t in components) * 1000, 2)
                for name in components[0]
            },
            "text": runs[0][0],
            "transcripts_stable": all(text == runs[0][0] for text, _ in runs),
            "execution_devices": runner.devices,
        }
        del runner
    result = {
        "audio_seconds": seconds,
        "runs": args.runs,
        "precision": "float32 weights" if args.fp32 else "per-channel INT8 weights",
        "lookahead": args.lookahead,
        "npu_turbo": args.turbo,
        "npu_dynamic_quantization": args.dynamic_quant,
        "npu_compiler_optimization": args.compiler_optimization,
        "devices": results,
    }
    if getattr(args, "weights", None):
        result["weight_file"] = str(args.weights)
        result["precision"] = "packed INT8 weights"
    if "CPU" in results and "NPU" in results:
        result["npu_speedup_vs_cpu"] = round(results["CPU"]["median_ms"] / results["NPU"]["median_ms"], 2)
        result["transcripts_match"] = results["CPU"]["text"] == results["NPU"]["text"]
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def buckets_arg(value):
    buckets = tuple(sorted(set(positive_int(part) for part in value.split(","))))
    if any(n % 8 for n in buckets):
        raise argparse.ArgumentTypeError("bucket sizes must be a multiple of 8 mel frames")
    return buckets


def main():
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("download", help="download the pinned official checkpoint")
    setup.add_argument("--model", type=Path, default=CHECKPOINT)
    commands.add_parser("devices", help="list OpenVINO devices")
    transcribe = commands.add_parser("transcribe", help="transcribe an audio file")
    bench = commands.add_parser("benchmark", help="measure warm latency and verify execution devices")
    for command in (transcribe, bench):
        command.add_argument("audio", type=Path)
        command.add_argument("--model", type=Path, default=CHECKPOINT)
        command.add_argument("--cache", type=Path)
        command.add_argument("--buckets", type=buckets_arg, default=BUCKETS)
        command.add_argument("--lookahead", type=positive_int, default=16)
        command.add_argument("--turbo", action="store_true")
        command.add_argument("--dynamic-quant", action="store_true")
        command.add_argument("--compiler-optimization", type=int, choices=[1, 2], default=1)
        precision = command.add_mutually_exclusive_group()
        precision.add_argument("--fp32", action="store_true")
        precision.add_argument("--weights", type=Path, help="use a separately packed Parakeet Ultra INT8 weight file")
    transcribe.add_argument("--device", choices=["NPU", "CPU", "GPU"], default="NPU")
    bench.add_argument("--devices", nargs="+", choices=["NPU", "CPU", "GPU"], default=["NPU", "CPU"])
    bench.add_argument("--runs", type=positive_int, default=5)
    bench.add_argument("--warmup", type=positive_int, default=1)
    args = parser.parse_args()
    if args.command == "devices":
        core = ov.Core()
        for device in core.available_devices:
            print(f"{device}  {core.get_property(device, 'FULL_DEVICE_NAME')}")
        return
    if args.command == "download":
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO, revision=REVISION, local_dir=args.model,
            allow_patterns=["model.safetensors", "config.json", "tokenizer.json"],
        )
        return
    if args.cache is None and args.weights is None:
        args.cache = CACHE
    audio = load_audio(args.audio)
    if args.command == "benchmark":
        print(json.dumps(benchmark(args, audio), ensure_ascii=False, indent=2))
        return
    text, _ = Transcriber(args.model, args.device, args).transcribe(audio)
    print(text)


if __name__ == "__main__":
    main()
