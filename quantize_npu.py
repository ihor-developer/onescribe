"""Fit and save Parakeet Ultra INT8 weight scales for OpenVINO."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as op
from safetensors import safe_open
from safetensors.numpy import save_file

from parakeet_npu import CHECKPOINT, HOP, REVISION, extract_features, load_audio
from ultra_graph import Graphs, f32, i32, int8_rows, reshape


def round_codes(weights, scale):
    return np.clip(np.rint(weights / scale), -127, 127)


def fit_scales(weights, group_size, activation_energy=None):
    row_width = weights.size // weights.shape[0]
    block_size = group_size or row_width
    if row_width % block_size:
        raise ValueError(f"Group size {block_size} does not divide weight row width {row_width}")
    groups = weights.reshape(-1, block_size)
    if activation_energy is not None and group_size:
        raise ValueError("Speech-calibrated scales require per-row quantization")
    importance = 1 if activation_energy is None else activation_energy.reshape(1, -1)
    codes = np.empty(groups.shape, dtype=np.int8)
    scales = np.empty((len(groups), 1), dtype=np.float16)
    squared_error = 0.0
    groups_per_batch = max(1, (1 << 20) // block_size)
    min_scale = np.float32(np.finfo(np.float16).smallest_subnormal)

    def representable(scale):
        return f32(np.maximum(scale, min_scale).astype(np.float16))

    for start in range(0, len(groups), groups_per_batch):
        end = start + groups_per_batch
        block = groups[start:end]
        initial = np.max(np.abs(block), axis=1, keepdims=True) / 127
        best_scale = representable(initial)
        best_codes = round_codes(block, best_scale)
        best_error = np.sum((block - best_scale * best_codes) ** 2 * importance, axis=1, keepdims=True)
        for fraction in (1.0, 0.97, 0.9, 0.8):
            scale = representable(initial * fraction)
            for _ in range(2):
                samples = round_codes(block, scale)
                weighted = samples * importance
                energy = np.sum(weighted * samples, axis=1, keepdims=True)
                numerator = np.sum(weighted * block, axis=1, keepdims=True)
                fitted = numerator / np.maximum(energy, 1)
                scale = representable(fitted)
                samples = round_codes(block, scale)
                error = np.sum((block - scale * samples) ** 2 * importance, axis=1, keepdims=True)
                improved = error < best_error
                best_scale = np.where(improved, scale, best_scale)
                best_codes = np.where(improved, samples, best_codes)
                best_error = np.minimum(best_error, error)
        codes[start:end] = best_codes
        scales[start:end] = best_scale
        squared_error += np.sum(best_error, dtype=np.float64)

    if group_size:
        return codes.reshape(weights.shape[0], -1, group_size), scales.reshape(weights.shape[0], -1, 1), squared_error
    return codes.reshape(weights.shape), scales.reshape(weights.shape[0], *([1] * (weights.ndim - 1))), squared_error


class CalibrationGraph(Graphs):
    def __init__(self, source, config):
        super().__init__(source, config, quantized=False)
        self.valid = None
        self.observations = {}

    def observation_mask(self, valid):
        self.valid = valid

    def observe_input(self, x, name):
        if self.valid is None:
            return
        frames = x.get_output_shape(0)[1]
        mask = reshape(self.valid, [1, frames, 1])
        squares = op.select(mask, op.multiply(x, x), f32(0))
        self.observations[name] = op.reduce_sum(squares, i32([0, 1]), False)


def calibrate(source, config, paths):
    if not paths:
        raise ValueError("Calibration requires at least one audio file")
    frames = 1280
    observer = CalibrationGraph(source, config)
    encoder = observer.encoder(frames)
    outputs = [result.input_value(0) for result in encoder.get_results()]
    outputs.extend(node.output(0) for node in observer.observations.values())
    model = ov.Model(outputs, encoder.get_parameters(), "ultra_calibration")
    core = ov.Core()
    request = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
    moments = {}
    count = 0
    for path in paths:
        audio = load_audio(path)
        # Center longer clips in the calibration window so the sample contains speech.
        maximum = frames * HOP
        start = max(0, (len(audio) - maximum) // 2)
        features = extract_features(audio[start:start + maximum])
        total, mels = features.shape
        inputs = np.zeros((1, frames, mels), dtype=np.float32)
        inputs[0, :total] = features
        observations = request.infer([inputs, i32([total])], share_inputs=True, share_outputs=True)
        for index, name in enumerate(observer.observations, 1):
            if name not in moments:
                moments[name] = np.zeros(observations[index].shape, dtype=np.float64)
            moments[name] += observations[index]
        count += (total + 7) // 8
    print(f"Calibrated {len(moments)} linear inputs on {len(paths)} recordings ({count} encoder frames).", flush=True)
    return {name: f32(total / count) for name, total in moments.items()}


def source_norm(name):
    suffixes = {
        ".feed_forward1.linear1": ".norm_feed_forward1",
        ".feed_forward2.linear1": ".norm_feed_forward2",
        ".self_attn.qkv": ".norm_self_att",
        ".conv.pointwise_conv1": ".norm_conv",
    }
    for suffix, norm in suffixes.items():
        if name.endswith(suffix):
            return name.removesuffix(suffix) + norm
    return None


def folded_scale(weights, energy):
    # Search on a uniform slice of rows before fitting every row at the chosen scale.
    sample = weights[::max(1, len(weights) // 128)]
    rms = np.sqrt(np.maximum(energy, 1e-8))
    rms /= np.exp(np.mean(np.log(rms)))
    best_error = np.inf
    best = None
    for exponent in (0.0, 0.25, 0.5, 0.75):
        scale = np.clip(rms ** exponent, 0.5, 2.0)
        transformed = sample * scale
        codes, step = int8_rows(transformed)
        error = np.sum((sample - codes * step / scale) ** 2 * energy, dtype=np.float64)
        if error < best_error:
            best_error = error
            best = scale
    return best


class WeightPacker(Graphs):
    def __init__(self, source, config, group_size, moments=None):
        super().__init__(source, config)
        self.group_size = group_size
        self.moments = moments or {}
        self.output = {}
        self.baseline_error = 0.0
        self.fitted_error = 0.0

    def compressed(self, weights, name):
        energy = self.moments.get(name)
        norm = source_norm(name) if energy is not None else None
        # Normalize importance per matrix to keep weights on a comparable scale.
        if energy is not None:
            energy = np.maximum(energy / max(float(energy.mean()), 1e-8), 1e-4)
        codes, scale = int8_rows(weights)
        error = (weights - codes * scale) ** 2
        self.baseline_error += np.sum(error if energy is None else error * energy, dtype=np.float64)
        if norm is not None:
            folded = folded_scale(weights, energy)
            self.output[norm + ".input_scale"] = folded
            weights = weights * folded
            energy = energy / folded ** 2
        codes, scale, error = fit_scales(weights, self.group_size, energy)
        self.fitted_error += error
        self.output[name + ".codes"] = codes
        self.output[name + ".scale"] = scale
        # Track the graph's shape without holding another copy of its weights.
        return op.broadcast(f32(0), i32(weights.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group-size", type=int, choices=[0, 32, 64, 128], default=0,
                        help="number of weights sharing a scale. Zero fits one scale per row")
    parser.add_argument("--calibration", type=Path, help="JSON array of paths to calibration audio clips")
    args = parser.parse_args()
    if args.calibration and args.group_size:
        parser.error("--calibration requires per-row quantization (--group-size 0)")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads((CHECKPOINT / "config.json").read_text(encoding="utf-8"))
    weights = safe_open(CHECKPOINT / "model.safetensors", framework="np")
    moments = None
    if args.calibration:
        paths = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
        moments = calibrate(weights, config, paths)
    packer = WeightPacker(weights, config, args.group_size, moments)
    packer.encoder(8)
    packer.predict_and_join(1)
    metadata = {
        "format": "parakeet-ultra-int8-v2",
        "source_revision": REVISION,
        "scale_fit": "speech-weighted squared reconstruction error" if moments else "squared weight reconstruction error",
        "group_size": str(args.group_size),
        "baseline_squared_error": str(packer.baseline_error),
        "packed_squared_error": str(packer.fitted_error),
    }
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
        temporary = Path(temp_dir) / args.output.name
        save_file(packer.output, temporary, metadata=metadata)
        temporary.rename(args.output)
    ratio = packer.fitted_error / packer.baseline_error
    count = sum(key.endswith(".codes") for key in packer.output)
    print(f"Saved {count} INT8 matrices to {args.output}. Fitting error is {ratio:.1%} of baseline.")


if __name__ == "__main__":
    main()
