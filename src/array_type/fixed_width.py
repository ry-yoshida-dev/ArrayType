"""Array types fixed to one dtype, named after that dtype.

Use these when the width matters, such as model inputs in ``float32`` or images in ``uint8``.
"""

import numpy as np
from numpy.typing import NDArray

type Float16Array = NDArray[np.float16]
type Float32Array = NDArray[np.float32]
type Float64Array = NDArray[np.float64]

type Int8Array = NDArray[np.int8]
type Int16Array = NDArray[np.int16]
type Int32Array = NDArray[np.int32]
type Int64Array = NDArray[np.int64]

type UInt8Array = NDArray[np.uint8]
type UInt16Array = NDArray[np.uint16]
type UInt32Array = NDArray[np.uint32]
type UInt64Array = NDArray[np.uint64]

type Complex64Array = NDArray[np.complex64]
type Complex128Array = NDArray[np.complex128]
