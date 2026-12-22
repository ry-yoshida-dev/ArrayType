"""Array types that accept any width within a dtype family.

Use these for parameters that work with any precision, such as ``float32`` and ``float64``
alike.
"""

import numpy as np
from numpy.typing import NDArray

type NumericArray = NDArray[np.integer | np.floating]
type FloatArray = NDArray[np.floating]
type IntegerArray = NDArray[np.integer]
type SignedIntegerArray = NDArray[np.signedinteger]
type UnsignedIntegerArray = NDArray[np.unsignedinteger]
type ComplexArray = NDArray[np.complexfloating]
type BoolArray = NDArray[np.bool_]
type StringArray = NDArray[np.str_]

# np.intp is the dtype NumPy returns for indices, such as from argsort and nonzero.
type IndexArray = NDArray[np.intp]
