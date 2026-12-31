# Third-party notices

VigenFlow's own source code uses the [Apache License 2.0](LICENSE). The files and
libraries below come from other projects and stay under their own licenses.
Model weights and LoRAs are separate; see
[MODEL_LICENSES.md](https://github.com/jia1217/vigenflow/blob/main/MODEL_LICENSES.md).

## Source code in this repository

| Files | Origin or copyright | License |
|---|---|---|
| Parts of the NPU host code in `runtime/` and `models/` | Copyright (c) 2025 ngdymx | [MIT](LICENSES/MIT-npu-host-code.txt) |
| AI Engine kernels in `npu_designs/` that carry an AMD header | AMD [mlir-aie](https://github.com/Xilinx/mlir-aie), Copyright (C) 2022-2025 Advanced Micro Devices, Inc. | [Apache 2.0](LICENSE) with the [LLVM exception](LICENSES/LLVM-exception.txt) |
| [aie_kernel_utils.h](npu_designs/common/aie_kernel_utils.h) | AMD mlir-aie, Copyright (C) 2014-2022 Xilinx, Inc. and 2022-2025 Advanced Micro Devices, Inc. | MIT, [text below](#aie_kernel_utilsh) |
| [amdxdna_accel.h](runtime/amdxdna_accel.h) | AMD [xdna-driver](https://github.com/amd/xdna-driver), Copyright (C) 2022-2024 Advanced Micro Devices, Inc. | [GPL 2.0](LICENSES/GPL-2.0.txt) with the [Linux syscall note](LICENSES/Linux-syscall-note.txt) |

These files were modified for VigenFlow. The syscall note lets programs under
other licenses include `amdxdna_accel.h`. The header itself stays under GPL 2.0.

## Libraries used by the programs

These libraries are not stored in this repository. The build links to them or
compiles them in, so their notices apply to the built programs.

| Component | License |
|---|---|
| [nlohmann/json](https://github.com/nlohmann/json) | MIT, [text below](#nlohmannjson) |
| [stb](https://github.com/nothings/stb) | MIT or public domain |
| [Boost](https://www.boost.org/) | Boost Software License 1.0 |
| [tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) | Apache 2.0 |
| [Hugging Face tokenizers](https://github.com/huggingface/tokenizers) and its [Rust dependencies](third_party/tokenizers.Cargo.lock) | Apache 2.0 for tokenizers; the dependencies have their own licenses |
| [SentencePiece](https://github.com/google/sentencepiece) | Apache 2.0 |
| [Oniguruma](https://github.com/kkos/oniguruma) | BSD 2-Clause, [text below](#oniguruma) |
| [libpng](http://www.libpng.org/pub/png/libpng.html) | PNG Reference Library License v2 |
| [zlib](https://zlib.net/) | zlib |
| [AMD XRT](https://github.com/Xilinx/XRT) | Apache 2.0 for the user-space library |
| GCC runtime libraries, including OpenMP | GPL 3.0 with the GCC Runtime Library Exception |

## nlohmann/json

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Oniguruma

```text
Copyright (c) 2002-2021  K.Kosako  <kkosako0@gmail.com>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```

## aie_kernel_utils.h

```text
MIT License

Copyright (C) 2014 - 2022 Xilinx, Inc. All rights reserved.
Copyright (C) 2022 - 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
