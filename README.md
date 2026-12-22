# ArrayType

## Overview

ArrayType (`array_type`) provides type aliases for NumPy arrays, named by dtype, so that one name always means the same dtype across packages.

| Kind | Aliases | Use when |
| ---- | ------- | -------- |
| Dtype family | `NumericArray`, `FloatArray`, `IntegerArray`, `SignedIntegerArray`, `UnsignedIntegerArray`, `ComplexArray`, `BoolArray`, `StringArray`, `IndexArray` (`np.intp`) | Any width is accepted, such as `float32` and `float64` alike |
| Fixed width | `Float16Array` to `Float64Array`, `Int8Array` to `Int64Array`, `UInt8Array` to `UInt64Array`, `Complex64Array`, `Complex128Array` | The width matters, such as model inputs in `float32` or images in `uint8` |

A family name such as `FloatArray` never stands for one width. Domain-specific aliases, such as label, mask, or image arrays, belong in the package that defines the domain.

## Installation

```bash
uv add git+https://github.com/ry-yoshida-dev/ArrayType
```

or, from a clone, `uv sync`.

## Usage

```python
import numpy as np

from array_type import BoolArray, FloatArray, Float32Array, IndexArray


def to_model_input(values: FloatArray, scale: float) -> Float32Array:
    return (values * scale).astype(np.float32)


def top_indices(scores: FloatArray, is_valid: BoolArray, count: int) -> IndexArray:
    return np.argsort(np.where(is_valid, scores, -np.inf))[::-1][:count]
```
