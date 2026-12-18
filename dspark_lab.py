import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import httpx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from tokenizers import Tokenizer

from checkpoint_io import HttpByteRangeSource, SafetensorsRangeReader
from sgl_jax.srt.configs.dspark import (
    INKLING_SMALL_DSPARK_REPO,
    INKLING_SMALL_DSPARK_REVISION,
    INKLING_SMALL_NVFP4_REPO,
    INKLING_SMALL_NVFP4_REVISION,
)
from sgl_jax.srt.models.dspark import DSparkMarkovHead
from sgl_jax.srt.utils.mesh_utils import create_device_mesh

ROOT = Path(__file__).resolve().parent
KERNELS = ROOT / "engine/sglang-jax/python/sgl_jax/srt/kernels"
DRAFT = f"https://huggingface.co/{INKLING_SMALL_DSPARK_REPO}/resolve/{INKLING_SMALL_DSPARK_REVISION}"
TARGET = f"https://huggingface.co/{INKLING_SMALL_NVFP4_REPO}/resolve/{INKLING_SMALL_NVFP4_REVISION}"
WEIGHT_SHA = "812ca01bd58aca82a17cde34fbd12a345bd80888e4d2fa913236d31181f977f9"
TOKENIZER_SHA = "9fb6333a7db8fe5da90728e741e4a3ee4ac2ae12c5dd4958cc6f31688787d3c2"


def head_bytes(client):
    url = f"{DRAFT}/model.safetensors"
    response = client.get(url, headers={"Range": "bytes=0-7"})
    response.raise_for_status()
    size = int(response.headers["content-range"].split("/")[-1])
    reader = SafetensorsRangeReader(HttpByteRangeSource(url, size, client))
    first, second = [reader.metadata(f"markov_head.markov_w{i}.weight") for i in (1, 2)]
    if (
        first.stop != second.start
        or first.shape != second.shape
        or first.shape != (201024, 256)
    ):
        raise ValueError("Unexpected Markov head layout")
    return reader.source.read(first.start, second.stop)


def cached(path, digest, fetch):
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                return path
        raise ValueError(f"Invalid checksum for {path}")
    data = fetch()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Wrong download for {path.name}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).replace(path)
    return path


def load(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        tokens = cached(
            cache / "tokenizer.json",
            TOKENIZER_SHA,
            lambda: client.get(f"{TARGET}/tokenizer.json").raise_for_status().content,
        )
        weights = cached(cache / "markov.bf16", WEIGHT_SHA, lambda: head_bytes(client))
    rows = np.memmap(
        weights, mode="r", dtype=ml_dtypes.bfloat16, shape=(2, 201024, 256)
    )
    return Tokenizer.from_file(str(tokens)), rows


def corrections(previous, candidates, w1, w2):
    left = w1[previous].astype(np.float32)
    right = w2[candidates].astype(np.float32)
    return np.einsum("...i,...i->...", left, right)


def check_engine(previous, w1, w2):
    mesh = create_device_mesh(
        ici_parallelism=[1, 1], dcn_parallelism=[1, 1], devices=[jax.devices()[0]]
    )
    with jax.set_mesh(mesh):
        config = SimpleNamespace(vocab_size=len(w1), markov_rank=w1.shape[1])
        head = DSparkMarkovHead(config, mesh, dtype=jnp.bfloat16)
        head.markov_w1.embedding[...] = jnp.asarray(w1)
        head.markov_w2.weight[...] = jnp.asarray(w2.T)
        engine = head.bias(head.embedding(jnp.asarray(previous, dtype=jnp.int32)))
        reference = w1[previous].astype(np.float32) @ w2.astype(np.float32).T
        delta = np.abs(np.asarray(engine, dtype=np.float32) - reference)
        np.testing.assert_allclose(
            engine.astype(jnp.float32), reference, rtol=0.004, atol=0.0001
        )
        return {"values": int(delta.size), "max_abs_error": float(delta.max())}


def contrast(tokenizer, weights, prompts, candidates):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefixes = [encode(p) for p in prompts]
    continuations = [encode(c) for c in candidates]
    if any(not ids for ids in prefixes) or any(len(ids) != 1 for ids in continuations):
        raise ValueError(
            "Each prefix needs a token and each continuation must be one token"
        )
    if continuations[0] == continuations[1]:
        raise ValueError("Choose distinct continuations")
    for p, ids in zip(prompts, prefixes, strict=True):
        for c, tail in zip(candidates, continuations, strict=True):
            if encode(p + c) != ids + tail:
                raise ValueError(f"Token boundary changes at {p!r} + {c!r}")
    prev = np.array([ids[-1] for ids in prefixes])
    choices = np.array(continuations).ravel()
    bias = corrections(prev[:, None], choices[None, :], *weights)
    margin = bias[:, 0] - bias[:, 1]
    return {
        "prefixes": prompts,
        "token_ids": prefixes,
        "candidates": candidates,
        "bias_margin": margin.tolist(),
        "swap_delta": float(margin[1] - margin[0]),
    }


def token_class(text):
    if text.isspace():
        return "whitespace"
    if text.strip().isidentifier():
        return "identifier"
    if text.strip().isdecimal():
        return "number"
    return "other"


def shuffle_mean(previous, observed, w1, w2):
    def center(ids, matrix):
        tokens, counts = np.unique(ids, return_counts=True)
        return (counts @ matrix[tokens].astype(np.float64)) / len(ids)

    return center(previous, w1) @ center(observed, w2)


def corpus(ids, weights, tokenizer):
    if len(ids) < 3:
        raise ValueError("Need at least three tokens")
    previous, observed = ids[:-1], ids[1:]
    classes = {i: token_class(tokenizer.decode([int(i)])) for i in np.unique(previous)}
    labels = np.array([classes[i] for i in previous])
    matched = 0.0
    for label in np.unique(labels):
        mask = labels == label
        matched += mask.mean() * shuffle_mean(previous[mask], observed[mask], *weights)
    total = 0.0
    for start in range(0, len(previous), 4096):
        idx = slice(start, start + 4096)
        total += corrections(previous[idx], observed[idx], *weights).sum(
            dtype=np.float64
        )
    bias = total / len(previous)
    return {
        "transitions": len(previous),
        "mean_bias": bias,
        "shuffle_mean": shuffle_mean(previous, observed, *weights),
        "matched_shuffle_mean": matched,
        "matched_difference": bias - matched,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/inkle/dspark-lab"
    )
    parser.add_argument("--pair", nargs=4, metavar=("BASE", "PATCH", "FIRST", "SECOND"))
    parser.add_argument("--file", type=Path, action="append")
    args = parser.parse_args()
    tokenizer, weights = load(args.cache)
    examples = (
        [args.pair]
        if args.pair
        else [
            ("jnp", "pl", ".arange", ".load"),
            ("jnp", "np", ".arange", ".load"),
            ("a[", "a(", "0", "1"),
        ]
    )
    results = [contrast(tokenizer, weights, pair[:2], pair[2:]) for pair in examples]
    previous = sorted({ids[-1] for row in results for ids in row["token_ids"]})
    checks = check_engine(np.asarray(previous), *weights)
    files = args.file or [
        KERNELS / "update_kv_cache/update_kv_cache.py",
        KERNELS / "ragged_paged_attention/ragged_paged_attention.py",
        ROOT / "engine/sglang-jax/python/sgl_jax/srt/models/dspark.py",
    ]
    measurements = []
    for path in files:
        content = path.read_bytes()
        ids = tokenizer.encode(content.decode(), add_special_tokens=False).ids
        stats = corpus(np.array(ids), weights, tokenizer)
        measurements.append(
            {"file": path.name, "sha256": hashlib.sha256(content).hexdigest(), **stats}
        )
    print(
        json.dumps(
            {
                "draft": INKLING_SMALL_DSPARK_REVISION,
                "target": INKLING_SMALL_NVFP4_REVISION,
                "backend": jax.default_backend(),
                "engine_check": checks,
                "examples": results,
                "files": measurements,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
