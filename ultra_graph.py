"""Build static OpenVINO graphs from the official Parakeet Ultra checkpoint."""

import numpy as np
import openvino as ov
from openvino import opset13 as op


def f32(value):
    return np.asarray(value, dtype=np.float32)


def i32(value):
    return np.asarray(value, dtype=np.int32)


def reshape(value, shape):
    return op.reshape(value, i32(shape), False)


def int8_rows(weights):
    axes = tuple(range(1, weights.ndim))
    scale = np.maximum(np.max(np.abs(weights), axis=axes, keepdims=True) / 127, 1e-8)
    codes = np.rint(weights / scale).clip(-127, 127).astype(np.int8)
    return codes, scale


class Graphs:
    def __init__(self, tensors, config, quantized=True, packed=None):
        self.tensors = tensors
        self.names = set(tensors.keys())
        self.config = config
        self.quantized = quantized
        self.packed = packed
        self.packed_names = set(packed.keys()) if packed is not None else set()
        self.encoder_config = config["encoder_config"]

    def weight(self, name):
        return f32(self.tensors.get_tensor(name))

    def compressed(self, weights, name):
        if not self.quantized:
            return op.constant(weights)
        if self.packed is not None:
            codes = self.packed.get_tensor(name + ".codes")
            scale = f32(self.packed.get_tensor(name + ".scale"))
            values = op.multiply(op.convert(op.constant(codes), "f32"), scale)
            return reshape(values, weights.shape) if codes.shape != weights.shape else values
        codes, scale = int8_rows(weights)
        return op.multiply(op.convert(op.constant(codes), "f32"), scale)

    def linear(self, x, name):
        weights = self.weight(name + ".weight")
        # Conformer 1x1 convolutions are linears over the last dimension.
        weights = weights.reshape(weights.shape[:2])
        self.observe_input(x, name)
        y = op.matmul(x, self.compressed(weights, name), False, True)
        if name + ".bias" in self.names:
            y = op.add(y, self.weight(name + ".bias"))
        return y

    def norm(self, x, name):
        x = op.mvn(x, i32([-1]), True, 1e-5, "inside_sqrt")
        weight = self.weight(name + ".weight")
        bias = self.weight(name + ".bias")
        scale_key = name + ".input_scale"
        if scale_key in self.packed_names:
            scale = self.packed.get_tensor(scale_key)
            weight = weight / scale
            bias = bias / scale
        return op.add(op.multiply(x, weight), bias)

    def observe_input(self, x, name):
        """Hook for offline calibration of linear inputs."""

    def observation_mask(self, valid):
        """Hook for excluding padded encoder frames during calibration."""

    def subsample(self, features, length):
        prefix = "encoder.subsampling"
        channels = self.encoder_config["subsampling_conv_channels"]
        mel_bins = self.encoder_config["num_mel_bins"]
        steps = features.get_output_shape(0)[1]
        x = reshape(features, [1, 1, steps, mel_bins])
        for index in (0, 2, 3, 5, 6):
            name = f"{prefix}.layers.{index}"
            kernel = self.weight(name + ".weight")
            bias = self.weight(name + ".bias").reshape(1, channels, 1, 1)
            stride = 2 if kernel.shape[-1] == 3 else 1
            pad = (kernel.shape[-1] - 1) // 2
            pads = [pad, pad]
            strides = [stride, stride]
            if index in (2, 5):
                group_kernel = kernel.reshape(channels, 1, 1, 3, 3)
                x = op.group_convolution(x, group_kernel, strides, pads, pads, [1, 1])
            else:
                weights = self.compressed(kernel, name) if stride == 1 else kernel
                x = op.convolution(x, weights, strides, pads, pads, [1, 1])
            x = op.add(x, bias)
            if stride == 2:
                steps = (steps + 1) // 2
                length = op.divide(op.add(length, i32(1)), i32(2))
            valid = op.less(i32(np.arange(steps).reshape(1, 1, steps, 1)), length)
            x = op.select(valid, x, f32(0))
            if index in (0, 3, 6):
                x = op.relu(x)
        x = op.transpose(x, i32([0, 2, 1, 3]))
        x = reshape(x, [1, steps, channels * (mel_bins // 8)])
        return self.linear(x, prefix + ".linear"), length

    def attention(self, x, pos, mask, prefix):
        width = self.encoder_config["hidden_size"]
        heads = self.encoder_config["num_attention_heads"]
        depth = width // heads
        steps = x.get_output_shape(0)[1]
        weights = np.concatenate([
            self.weight(prefix + f".{projection}_proj.weight") for projection in ("q", "k", "v")
        ])
        name = prefix + ".qkv"
        self.observe_input(x, name)
        qkv = op.matmul(x, self.compressed(weights, name), False, True)
        projections = op.split(qkv, i32(-1), 3)
        q, k, v = [
            op.transpose(reshape(projections.output(i), [1, steps, heads, depth]), i32([0, 2, 1, 3]))
            for i in range(3)
        ]
        q_content = op.add(q, self.weight(prefix + ".bias_u").reshape(1, heads, 1, depth))
        q_position = op.add(q, self.weight(prefix + ".bias_v").reshape(1, heads, 1, depth))
        position_weights = self.weight(prefix + ".relative_k_proj.weight")
        if self.quantized and self.packed is None:
            codes, scale = int8_rows(position_weights)
            position_weights = codes * scale
        relative_keys = (pos @ position_weights.T).reshape(1, 2 * steps - 1, heads, depth)
        relative_keys = relative_keys.transpose(0, 2, 1, 3).copy()
        rel = op.matmul(q_position, relative_keys, False, True)
        rel = op.pad(rel, i32([0, 0, 0, 1]), i32([0, 0, 0, 0]), "constant", f32(0))
        rel = reshape(rel, [1, heads, 2 * steps, steps])
        rel = op.slice(rel, i32([1]), i32([2 * steps]), i32([1]), i32([2]))
        rel = reshape(rel, [1, heads, steps, 2 * steps - 1])
        rel = op.slice(rel, i32([0]), i32([steps]), i32([1]), i32([3]))
        content = op.matmul(q_content, k, False, True)
        scores = op.multiply(op.add(content, rel), f32(depth ** -0.5))
        scores = op.select(mask, scores, f32(-10000))
        x = op.matmul(op.softmax(scores, -1), v, False, False)
        x = reshape(op.transpose(x, i32([0, 2, 1, 3])), [1, steps, width])
        return self.linear(x, prefix + ".o_proj")

    def conformer_conv(self, x, mask, prefix):
        width = self.encoder_config["hidden_size"]
        kernel = self.weight(prefix + ".depthwise_conv.weight")
        pad = (kernel.shape[-1] - 1) // 2
        x = self.linear(x, prefix + ".pointwise_conv1")
        gates = op.split(x, i32(-1), 2)
        x = op.multiply(gates.output(0), op.sigmoid(gates.output(1)))
        x = op.transpose(op.select(mask, x, f32(0)), i32([0, 2, 1]))
        x = op.group_convolution(x, kernel.reshape(width, 1, 1, -1), [1], [pad], [pad], [1])
        if prefix + ".depthwise_conv.bias" in self.names:
            x = op.add(x, self.weight(prefix + ".depthwise_conv.bias").reshape(1, width, 1))
        norm = prefix + ".norm"
        scale = self.weight(norm + ".weight") / np.sqrt(self.weight(norm + ".running_var") + 1e-5)
        bias = self.weight(norm + ".bias") - self.weight(norm + ".running_mean") * scale
        x = op.transpose(x, i32([0, 2, 1]))
        x = op.add(op.multiply(x, scale), bias)
        return self.linear(op.swish(x), prefix + ".pointwise_conv2")

    def feed_forward(self, x, prefix, index):
        y = self.norm(x, f"{prefix}.norm_feed_forward{index}")
        name = f"{prefix}.feed_forward{index}"
        y = self.linear(op.swish(self.linear(y, name + ".linear1")), name + ".linear2")
        return op.add(x, op.multiply(y, f32(0.5)))

    def encoder(self, frames):
        width = self.encoder_config["hidden_size"]
        mel_bins = self.encoder_config["num_mel_bins"]
        features = op.parameter([1, frames, mel_bins], np.float32, name="features")
        length = op.parameter([1], np.int32, name="length")
        x, valid_steps = self.subsample(features, length)
        steps = x.get_output_shape(0)[1]
        valid = op.less(i32(np.arange(steps)), valid_steps)
        self.observation_mask(valid)
        conv_mask = reshape(valid, [1, steps, 1])
        attn_mask = reshape(valid, [1, 1, 1, steps])
        freq = 10000 ** (-f32(np.arange(0, width, 2)) / width)
        angles = f32(np.arange(steps - 1, -steps, -1))[:, None] * freq
        pos = np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(2 * steps - 1, width)
        for index in range(self.encoder_config["num_hidden_layers"]):
            prefix = f"encoder.layers.{index}"
            x = self.feed_forward(x, prefix, 1)
            y = self.norm(x, prefix + ".norm_self_att")
            x = op.add(x, self.attention(y, pos, attn_mask, prefix + ".self_attn"))
            y = self.norm(x, prefix + ".norm_conv")
            x = op.add(x, self.conformer_conv(y, conv_mask, prefix + ".conv"))
            x = self.feed_forward(x, prefix, 2)
            x = self.norm(x, prefix + ".norm_out")
        x = self.linear(x, "encoder_projector")
        return ov.Model([x], [features, length], f"ultra_encoder_{frames}")

    def prediction_step(self, token, state):
        width = self.config["decoder_hidden_size"]
        layers = self.config["num_decoder_layers"]
        hiddens, cells = [], []
        x = op.gather(self.weight("decoder.embedding.weight"), token, i32(0))
        for layer in range(layers):
            prefix = "decoder.lstm"
            h = op.gather(state, i32([layer]), i32(0))
            c = op.gather(state, i32([layers + layer]), i32(0))
            weights = np.concatenate([
                self.weight(f"{prefix}.weight_ih_l{layer}"),
                self.weight(f"{prefix}.weight_hh_l{layer}"),
            ], axis=1)
            bias = self.weight(f"{prefix}.bias_ih_l{layer}") + self.weight(f"{prefix}.bias_hh_l{layer}")
            gates = op.add(op.matmul(op.concat([x, h], 1), self.compressed(weights, f"{prefix}.gates{layer}"),
                                     False, True), bias)
            gates = op.split(gates, i32(-1), 4)
            i, f, g, o = (gates.output(n) for n in range(4))
            c = op.add(op.multiply(op.sigmoid(f), c), op.multiply(op.sigmoid(i), op.tanh(g)))
            x = op.multiply(op.sigmoid(o), op.tanh(c))
            hiddens.append(x)
            cells.append(c)
        x = self.linear(x, "decoder.decoder_projector")
        return x, op.concat(hiddens + cells, 0)

    def join(self, frame, prediction):
        vocab = self.config["vocab_size"]
        total = vocab + len(self.config["durations"])
        logits = self.linear(op.relu(op.add(frame, prediction)), "joint.head")
        tokens = op.slice(logits, i32([0]), i32([vocab]), i32([1]), i32([1]))
        durations = op.slice(logits, i32([vocab]), i32([total]), i32([1]), i32([1]))
        ids = [op.topk(y, i32(1), 1, "max", "none", "i32").output(1) for y in (tokens, durations)]
        return op.concat(ids, 1)

    def joiner(self, lookahead):
        width = self.config["decoder_hidden_size"]
        frame = op.parameter([lookahead, width], np.float32, name="frame")
        prediction = op.parameter([1, width], np.float32, name="prediction")
        return ov.Model([self.join(frame, prediction)], [frame, prediction], f"ultra_joiner_{lookahead}")

    def predict_and_join(self, lookahead):
        width = self.config["decoder_hidden_size"]
        layers = self.config["num_decoder_layers"]
        frame = op.parameter([lookahead, width], np.float32, name="frame")
        token = op.parameter([1], np.int32, name="token")
        state = op.parameter([2 * layers, width], np.float32, name="state")
        prediction, next_state = self.prediction_step(token, state)
        choices = self.join(frame, prediction)
        return ov.Model(
            [choices, prediction, next_state], [frame, token, state], f"ultra_predict_and_join_{lookahead}"
        )
