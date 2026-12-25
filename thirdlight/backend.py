"""Backend selection and the array namespace for library linear algebra.

Dense linear algebra goes through a namespace handle bound to NumPy/SciPy or CuPy.
Elementwise numerical kernels are separate: :mod:`gateburner.kernels` compiles them
for either target from one source, and :func:`context` launches them.
"""

import functools
import os

import numpy as np
from gateburner.backend import Context

_ENV = "THIRDLIGHT_BACKEND"


@functools.lru_cache(maxsize=1)
def cuda_available():
    """True if a usable CUDA device and CuPy are present."""
    try:
        import cupy  # pylint: disable=import-outside-toplevel

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # pylint: disable=broad-except
        return False


def selected():
    """Return the active backend name, "cuda" or "cpu"."""
    choice = os.environ.get(_ENV, "auto").lower()
    if choice not in ("auto", "cpu", "cuda"):
        raise ValueError(f"{_ENV} must be one of auto, cpu, cuda; got {choice!r}")
    if choice == "cuda":
        if not cuda_available():
            raise RuntimeError(f"{_ENV}=cuda but no CUDA device is available")
        return "cuda"
    if choice == "cpu":
        return "cpu"
    return "cuda" if cuda_available() else "cpu"


def array_namespace():
    """Return the array module (``numpy`` or ``cupy``) for the active backend."""
    if selected() == "cuda":
        import cupy  # pylint: disable=import-outside-toplevel

        return cupy
    return np


def cholesky(matrix):
    """Lower factor of ``matrix`` on the active backend, raising where it is indefinite.

    CuPy's default is to return NaNs there, NumPy's to raise ``LinAlgError``.
    """
    if selected() == "cuda":
        import cupy  # pylint: disable=import-outside-toplevel
        import cupyx  # pylint: disable=import-outside-toplevel

        with cupyx.errstate(linalg="raise"):
            return cupy.linalg.cholesky(cupy.asarray(matrix))
    return np.linalg.cholesky(matrix)


def asnumpy(x):
    """Return ``x`` as a NumPy array, copying off the device if needed."""
    return np.asarray(x.get() if hasattr(x, "get") else x)


def context(dtype=np.float64):
    """Launch context on the active backend, at the precision of ``dtype``."""
    single = np.dtype(dtype) == np.float32
    return Context(
        "cuda" if selected() == "cuda" else "cpu", "single" if single else "double"
    )
