# Third-party

## nGEN

`ngen/` is the nGEN header-only ISA code generator vendored from **oneDNN v3.15-rc**
(oneDNN's `third_party/ngen` directory). It is used by `xe_hpg/gen_prod.cpp` to emit the
Xe-HPG kernels. The library supports multiple Intel GPU generations, so it stays at the
release root rather than under an architecture directory.

License: MIT, see [`ngen/COPYRIGHT`](ngen/COPYRIGHT).
