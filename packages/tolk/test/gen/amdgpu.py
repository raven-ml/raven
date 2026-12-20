# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Compile HIP kernels for gfx1201 and keep the instructions LLVM writes.

    uv run packages/tolk/test/gen/amdgpu.py [--check] [--clang PATH]

renderer/amd/kernels.txt is what LLVM has each instruction of a kernel wait
for. Its kernels are those of renderer/cstyle's goldens that HIP compiles for
RDNA4, and the few written here, whose instructions meet the rare rules. A line
`# name` starts a kernel, and its listing follows, without the hints that change
its speed alone: s_delay_alu and s_clause.

Clang must be of LLVM 22: the rules for scalars that a vector instruction has
read are not in LLVM 19. With --check the script writes nothing and fails if the
file is not what Clang gives.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

TEST = Path(__file__).resolve().parent.parent
CORPUS = TEST / "renderer/amd/kernels.txt"
GOLDENS = TEST / "renderer/cstyle"

FLAGS = ["-x", "hip", "--cuda-device-only", "-nogpuinc", "-nogpulib",
         "--offload-arch=gfx1201", "-O3", "-mcumode", "-ffp-contract=off",
         "-fno-ident", "-S", "-o", "-", "-"]

# What ROCm's device libraries give, by the compiler's own functions. Those that
# no instruction computes are sums: a kernel waits for them alike.
PRELUDE = """
#define DEVICE extern "C" __attribute__((device, const)) inline
#define INDEX(name, builtin)                                              \\
  DEVICE unsigned long __ockl_get_##name(unsigned axis) {                 \\
    return axis == 0 ? builtin##x() : axis == 1 ? builtin##y()            \\
                                                : builtin##z();           \\
  }
INDEX(local_id, __builtin_amdgcn_workitem_id_)
INDEX(group_id, __builtin_amdgcn_workgroup_id_)
INDEX(local_size, __builtin_amdgcn_workgroup_size_)
#define OF_ONE(name, value)                                               \\
  DEVICE _Float16 __ocml_##name##_f16(_Float16 x) { return value; }       \\
  DEVICE float __ocml_##name##_f32(float x) { return value; }             \\
  DEVICE double __ocml_##name##_f64(double x) { return value; }
OF_ONE(trunc, __builtin_elementwise_trunc(x))
OF_ONE(sqrt, __builtin_elementwise_sqrt(x))
OF_ONE(exp2, x + x)
OF_ONE(log2, x + x)
OF_ONE(sin, x + x)
"""

BARRIER = """__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");"""

KERNEL = 'extern "C" __attribute__((global)) void '

KERNELS = {
    # A product of matrices that takes the last one's sum as a factor.
    "product_of_product": """
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
""" + KERNEL + """product_of_product(half8 *d, half8 *a) {
  int i = __ockl_get_local_id(0);
  half8 b = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a[i], a[i], a[i]);
  half8 c = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(b, a[i], a[i]);
  d[i] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a[i], c, c);
}
""",
    # Loops whose threads stop apart, with more scalars than vectors.
    "masks": KERNEL + """masks(float *d, float *a, int *n, int *m) {
  int i = __ockl_get_local_id(0) + 64 * __ockl_get_group_id(0);
  float sum = 0;
  for (int j = 0; j < n[i]; j++) {
    for (int k = 0; k < m[i + j]; k++) {
      float x = a[i + j * k];
      if (x < 0) break;
      if (x != 3) sum += x > 5 ? x : sum;
    }
    if (sum > a[j]) d[i + j] = sum;
  }
  d[i] = sum;
}
""",
    # Scalars that are indices, bounds and factors of the same loop.
    "scalars": KERNEL + """scalars(float *d, float *a, int n, long m, float s) {
  int i = __ockl_get_local_id(0);
  for (int j = 0; j < n; j++) {
    float sum = 0;
    for (long k = j; k < m; k += n) sum += a[i * k + j] * s;
    d[i + j * n] = sum * (j & 1 ? s : n);
  }
}
""",
    # Shared and global memory on both sides of a barrier in a loop.
    "shared": KERNEL + """shared(float *d, float *a, int n) {
  __attribute__((shared)) float s[256];
  int i = __ockl_get_local_id(0), g = __ockl_get_group_id(0);
  for (int j = 0; j < n; j++) {
    s[i] = a[i + j * n] + s[i ^ 1];
    d[i + g * n] = s[i];
  """ + BARRIER + """
    d[i + j * n + 1] += s[i ^ j] + a[i + g];
  """ + BARRIER + """
  }
}
""",
}

# The goldens of matrices that RDNA4 has no instruction for, by the part of
# their names.
OTHERS = re.compile(r"hip_(cdna|tc_|volatile)")

INSTRUCTION = re.compile(r"\t([sv]_|ds_|global_|scratch_|flat_)")
LABEL = re.compile(r"(\.LBB\w+):")


def listing(text):
    """The instructions and the labels of an assembler's output."""
    for line in text.splitlines():
        line = line.split(";")[0].rstrip()
        if label := LABEL.match(line):
            yield label[0]
        elif INSTRUCTION.match(line):
            if not line.startswith(("\ts_delay_alu", "\ts_clause")):
                yield line.strip()
        elif line.startswith("\t.section"):
            return


def compile_kernel(clang, name, source):
    run = subprocess.run([clang, *FLAGS], input=PRELUDE + source, text=True,
                         capture_output=True)
    if run.returncode != 0:
        sys.exit(f"{name}: {run.stderr}")
    code = run.stdout.split("%bb.0:", 1)[1]
    return f"# {name}\n" + "".join(l + "\n" for l in listing(code))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--clang", default="clang")
    args = parser.parse_args()
    goldens = {p.stem: p.read_text() for p in sorted(GOLDENS.glob("hip_*.golden"))
               if not OTHERS.match(p.name)}
    kernels = KERNELS | goldens
    text = "".join(compile_kernel(args.clang, *k) for k in kernels.items())
    if not args.check:
        CORPUS.write_text(text)
    elif text != CORPUS.read_text():
        sys.exit("kernels.txt is not what Clang gives")


if __name__ == "__main__":
    main()
