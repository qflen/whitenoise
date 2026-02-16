import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

extra_compile_args = ["-O3", "-fno-fast-math", "-std=c++17"]
extra_link_args = []
if sys.platform == "linux":
    extra_compile_args += ["-fopenmp"]
    extra_link_args += ["-fopenmp"]
elif sys.platform == "darwin":
    # macOS clang: OpenMP via libomp (brew). Detect at build time; if missing, build without OpenMP.
    import os
    import shutil
    import subprocess
    brew = shutil.which("brew")
    libomp_ok = False
    if brew:
        try:
            prefix = subprocess.check_output([brew, "--prefix", "libomp"], text=True).strip()
            if os.path.isdir(os.path.join(prefix, "include")) and os.path.isdir(
                os.path.join(prefix, "lib")
            ):
                extra_compile_args += ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include"]
                extra_link_args += [f"-L{prefix}/lib", "-lomp"]
                libomp_ok = True
        except subprocess.CalledProcessError:
            pass
    if not libomp_ok:
        print("NOTE: libomp not found; building native core without OpenMP.", file=sys.stderr)

ext = Pybind11Extension(
    "white_noise_atlas._native",
    sources=["src/cxx/bindings.cpp", "src/cxx/she_step.cpp", "src/cxx/structure_function.cpp"],
    include_dirs=["src/cxx"],
    cxx_std=17,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
