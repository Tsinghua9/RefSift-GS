"""Build the local gsplat kernels on first use."""

import sys
from pathlib import Path
from torch.utils.cpp_extension import load

source = Path(__file__).parent / "csrc"
_C = load(
    name="refsift_cuda",
    sources=[
        str(source / name) for name in ("ext.cpp", "projection.cu", "rasterization.cu", "sh.cu")
    ],
    extra_include_paths=[str(Path(sys.prefix) / "include")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
)
