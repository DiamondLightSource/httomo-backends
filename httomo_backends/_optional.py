"""Explain missing optional dependencies only when backend support is used."""

from contextlib import contextmanager


@contextmanager
def optional_backend_imports(module_name: str):
    """Keep internal import failures intact and explain backend requirements."""
    backend = module_name.split(".")[0]
    try:
        yield
    except ModuleNotFoundError as exc:
        if (
            backend not in {"httomolibgpu", "httomolib", "tomopy"}
            or not exc.name
            or exc.name.startswith("httomo_backends")
        ):
            raise
        if backend == "tomopy":
            hint = "Install TomoPy with 'conda install -c conda-forge tomopy'."
        else:
            extra = "gpu" if backend == "httomolibgpu" else "cpu-backends"
            hint = f"Install the optional dependencies with 'pip install httomo-backends[{extra}]'."
        raise ModuleNotFoundError(
            f"Cannot load support for {module_name}: {exc.name!r} is unavailable. "
            f"{hint} If the libraries are installed, check companion API compatibility "
            "and the CUDA setup for GPU methods; see the installation documentation.",
            name=exc.name,
        ) from exc
