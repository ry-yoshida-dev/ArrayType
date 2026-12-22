from typing import TypeAliasType, get_args, get_origin

import numpy as np
import pytest
from numpy.typing import NDArray

import array_type
from array_type import (
    BoolArray,
    Complex64Array,
    Complex128Array,
    ComplexArray,
    Float16Array,
    Float32Array,
    Float64Array,
    FloatArray,
    IndexArray,
    Int8Array,
    Int16Array,
    Int32Array,
    Int64Array,
    IntegerArray,
    NumericArray,
    SignedIntegerArray,
    StringArray,
    UInt8Array,
    UInt16Array,
    UInt32Array,
    UInt64Array,
    UnsignedIntegerArray,
)

EXPECTED_SCALAR_TYPES: dict[TypeAliasType, object] = {
    NumericArray: np.integer | np.floating,
    FloatArray: np.floating,
    IntegerArray: np.integer,
    SignedIntegerArray: np.signedinteger,
    UnsignedIntegerArray: np.unsignedinteger,
    ComplexArray: np.complexfloating,
    BoolArray: np.bool_,
    StringArray: np.str_,
    IndexArray: np.intp,
    Float16Array: np.float16,
    Float32Array: np.float32,
    Float64Array: np.float64,
    Int8Array: np.int8,
    Int16Array: np.int16,
    Int32Array: np.int32,
    Int64Array: np.int64,
    UInt8Array: np.uint8,
    UInt16Array: np.uint16,
    UInt32Array: np.uint32,
    UInt64Array: np.uint64,
    Complex64Array: np.complex64,
    Complex128Array: np.complex128,
}


def test_every_public_alias_is_checked() -> None:
    names: set[str] = {alias.__name__ for alias in EXPECTED_SCALAR_TYPES}
    assert names == set(array_type.__all__)


@pytest.mark.parametrize(
    ("alias", "scalar_type"), EXPECTED_SCALAR_TYPES.items(), ids=lambda value: str(value)
)
def test_alias_resolves_to_ndarray_of_scalar_type(
    alias: TypeAliasType, scalar_type: object
) -> None:
    value: object = alias.__value__
    assert get_origin(value) is NDArray
    assert get_args(value) == (scalar_type,)


def test_generic_aliases_accept_every_width() -> None:
    # Checked by mypy and basedpyright: each assignment must type-check.
    floats: list[FloatArray] = [
        np.zeros(1, dtype=np.float16),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float64),
    ]
    integers: list[IntegerArray] = [np.zeros(1, dtype=np.int8), np.zeros(1, dtype=np.uint64)]
    signed: SignedIntegerArray = np.zeros(1, dtype=np.int32)
    unsigned: UnsignedIntegerArray = np.zeros(1, dtype=np.uint16)
    numerics: list[NumericArray] = [np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)]
    complexes: list[ComplexArray] = [
        np.zeros(1, dtype=np.complex64),
        np.zeros(1, dtype=np.complex128),
    ]
    assert len(floats) + len(integers) + len(numerics) + len(complexes) == 9
    assert signed.dtype.kind == "i"
    assert unsigned.dtype.kind == "u"


def test_fixed_width_aliases_accept_their_dtype() -> None:
    arrays: list[object] = []
    float16: Float16Array = np.zeros(1, dtype=np.float16)
    float32: Float32Array = np.zeros(1, dtype=np.float32)
    float64: Float64Array = np.zeros(1, dtype=np.float64)
    int8: Int8Array = np.zeros(1, dtype=np.int8)
    int16: Int16Array = np.zeros(1, dtype=np.int16)
    int32: Int32Array = np.zeros(1, dtype=np.int32)
    int64: Int64Array = np.zeros(1, dtype=np.int64)
    uint8: UInt8Array = np.zeros(1, dtype=np.uint8)
    uint16: UInt16Array = np.zeros(1, dtype=np.uint16)
    uint32: UInt32Array = np.zeros(1, dtype=np.uint32)
    uint64: UInt64Array = np.zeros(1, dtype=np.uint64)
    complex64: Complex64Array = np.zeros(1, dtype=np.complex64)
    complex128: Complex128Array = np.zeros(1, dtype=np.complex128)
    arrays.extend(
        [float16, float32, float64, int8, int16, int32, int64]
        + [uint8, uint16, uint32, uint64, complex64, complex128]
    )
    assert len(arrays) == 13


def test_index_alias_matches_numpy_index_results() -> None:
    indices: IndexArray = np.argsort(np.array([3.0, 1.0, 2.0]))
    mask: BoolArray = indices > 0
    labels: StringArray = np.array(["a", "b"])
    assert indices.dtype == np.intp
    assert mask.dtype == np.bool_
    assert labels.dtype.kind == "U"
