"""Prepare native desktop model assets with the existing offline graph builder."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import openvino as ov
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ultra_graph import Graphs


BUCKETS = (256, 1120, 3072)
LOOKAHEAD = 16
VARIANTS = {
    "calibrated": ROOT / "models" / "int8-calibrated" / "weights.safetensors",
    "original": None,
}


def prepare(core, name, packed_path, compile_cache):
    source = ROOT / "models" / "source"
    output = ROOT / "models" / "desktop" / name
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    weights = safe_open(source / "model.safetensors", framework="np")
    packed = safe_open(packed_path, framework="np") if packed_path else None
    graphs = Graphs(weights, config, packed=packed)
    builders = {
        **{f"encoder-{size}": lambda size=size: graphs.encoder(size) for size in BUCKETS},
        "predict-join": lambda: graphs.predict_and_join(LOOKAHEAD),
        "join": lambda: graphs.joiner(LOOKAHEAD),
    }
    for stem, build in builders.items():
        xml, binary = output / f"{stem}.xml", output / f"{stem}.bin"
        if not (xml.is_file() and binary.is_file()):
            print(f"Exporting {name}/{stem}", flush=True)
            with TemporaryDirectory(dir=output) as temp:
                staging_xml = Path(temp) / xml.name
                staging_bin = Path(temp) / binary.name
                ov.serialize(build(), staging_xml, staging_bin)
                os.replace(staging_bin, binary)
                os.replace(staging_xml, xml)
        if compile_cache:
            print(f"Preparing NPU cache for {name}/{stem}", flush=True)
            cache = output / "cache"
            cache.mkdir(exist_ok=True)
            model = core.compile_model(str(xml), "NPU", {
                "CACHE_DIR": str(cache),
                "PERFORMANCE_HINT": "LATENCY",
                "NPU_COMPILATION_MODE_PARAMS": "optimization-level=1 performance-hint-override=latency",
                "NPU_TURBO": "NO",
                "NPU_COMPILER_DYNAMIC_QUANTIZATION": "NO",
            })
            devices = model.get_property("EXECUTION_DEVICES")
            if not devices or any(device.split(".")[0] != "NPU" for device in devices):
                raise RuntimeError(f"{name}/{stem} ran on {devices} instead of the NPU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VARIANTS)
    parser.add_argument("--skip-cache", action="store_true", help="export graphs without compiling them")
    args = parser.parse_args()
    core = None if args.skip_cache else ov.Core()
    for name in (args.model,) if args.model else VARIANTS:
        prepare(core, name, VARIANTS[name], not args.skip_cache)
