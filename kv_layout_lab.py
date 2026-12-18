import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sgl_jax.srt.mem_cache.memory_pool import merge_kv


def basis(pages, page_size, heads, width):
    axes = {
        "kind": 2,
        "page": pages,
        "token": page_size,
        "head": heads,
        "column": width,
    }
    if any(n <= 0 or n & (n - 1) for n in axes.values()) or width % 128:
        raise ValueError("Use powers of two and an unpadded multiple of 128 columns")

    def bits(order):
        return [
            (axis, bit)
            for axis in reversed(order)
            for bit in range(axes[axis].bit_length() - 1)
        ]

    source = bits(list(axes))
    target = bits(["page", "token", "head", "kind", "column"])
    return {f"{axis}[{bit}]": 1 << target.index((axis, bit)) for axis, bit in source}


def offsets(columns):
    size = 1 << len(columns)
    values = np.zeros(size, dtype=np.uint32)
    for bit, column in enumerate(columns):
        end = 1 << bit
        values[end : 2 * end] = values[:end] ^ column
    return values


def verify(pages=2, page_size=128, heads=8, width=128, hlo=None):
    columns = basis(pages, page_size, heads, width)
    predicted = offsets(list(columns.values()))
    shape = (pages * page_size, heads, width)
    arg = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
    executable = jax.jit(merge_kv).lower(arg, arg).compile()
    if hlo is not None:
        hlo.write_text(executable.as_text())
    source = np.arange(len(predicted), dtype=np.uint32).reshape(2, *shape)
    recovered = np.zeros_like(predicted)
    for bit in range(len(columns)):
        key, value = jnp.asarray((source >> bit) & 1, dtype=jnp.bfloat16)
        packed = executable(key, value)
        if packed.shape != (pages * page_size, 1, heads, 2, width):
            raise ValueError(f"Unexpected packed shape {packed.shape}")
        recovered |= np.asarray(packed, dtype=np.uint32).ravel() << bit
    np.testing.assert_array_equal(recovered[predicted], source.ravel())
    return {
        "backend": jax.default_backend(),
        "logical_cache_shape": [pages, page_size, heads, 2, width],
        "checked_elements": len(predicted),
        "bytes_per_element": 2,
        "input_bit_to_output_element_stride": columns,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hlo", type=Path)
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--heads", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.pages, args.page_size, args.heads, hlo=args.hlo), indent=2
        )
    )
