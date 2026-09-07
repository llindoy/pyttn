import os
import re
import subprocess
import sys
import shutil
from pathlib import Path

from setuptools import Extension, setup, find_packages
from setuptools.command.build_ext import build_ext

try:
    import ninja
    _ninja_import = True
except ImportError:
    _ninja_import = False

__version__ = "0.1.0"

# Available ADD ONs
# alias -> (env var, submodule directory, top-level package, default)
ADDONS = {
    "oqs":      ("PYTTN_BUILD_OQS",      "addons/pyttn-oqs",      "pyttn_oqs",      False),
    "circuit":  ("PYTTN_BUILD_CIRCUIT",  "addons/pyttn-circuit",  "pyttn_circuit",  False),
}


def _env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "t", "yes", "y", "on")


def _addon_packages():
    """(packages, package_dir) contributions of every enabled add-on."""
    here = Path(__file__).parent.resolve()
    packages, package_dir = [], {}
    for alias, (env, subdir, top, default) in ADDONS.items():
        if not _env_flag(env, default):
            print(f"pyttn: add-on {alias!r} not bundled ({env} is off)", file=sys.stderr)
            continue
        root = here / subdir
        if not (root / top / "__init__.py").is_file():
            raise SystemExit(
                f"pyttn: {env} is enabled but the {alias!r} add-on source is "
                f"missing at {subdir}/{top}/.\n"
                f"  It is a git submodule - fetch it with:\n"
                f"      git submodule update --init {subdir}\n"
                f"  (or all of them with `git submodule update --init --recursive`)\n"
                f"  To build without it instead, set {env}=0."
            )
        found = find_packages(where=str(root), include=[top, f"{top}.*"])
        if top not in found:
            raise SystemExit(f"pyttn: {subdir}/{top} is not an importable package")
        packages += found
        package_dir[top] = f"{subdir}/{top}"
        print(f"pyttn: bundling add-on {alias!r} from {subdir}", file=sys.stderr)
    return packages, package_dir


_addon_packages_, _addon_package_dir_ = _addon_packages()

class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = os.fspath(Path(sourcedir).resolve())
        rebuild_lib=os.environ.get('PYTTN_SKIP_BUILD_TTNPP_LIBRARY')
        rebuild=True
        if rebuild_lib is not None:
            if rebuild_lib.lower() in ('true', '1', 't'):
                rebuild = False
        self.rebuild = rebuild

        parallel_build=os.environ.get('PYTTN_PARALLELISE_COMPILATION')
        parallel=16
        if parallel_build is not None:
            if parallel_build.isdecimal():
                parallel = int(parallel_build)
        self.parallel=parallel

        print(rebuild_lib,file=sys.stderr)
        if rebuild:
            print("rebuilding with", parallel, "threads", file=sys.stderr)
        else:
            print("Reusing module",file=sys.stderr)

        self.cxx_compiler_path=os.environ.get('PYTTN_CXX_COMPILER')

        self.openmp = True
        use_openmp=os.environ.get('PYTTN_BUILD_SERIAL')
        if use_openmp is not None:
            if use_openmp.lower() in ('true', '1', 't'):
                self.openmp = False

        self.cuda = False
        use_cuda=os.environ.get('PYTTN_BUILD_CUDA')
        if use_cuda is not None:
            if use_cuda.lower() in ('true', '1', 't'):
                self.cuda = True

        # Overrides CMAKE_CUDA_ARCHITECTURES defaults to native if not set.
        self.cuda_arch = os.environ.get('PYTTN_CUDA_ARCH')

        # Opt-in pyttn._linalg_selftest module (C++ selftest battery for the dynamic-rank
        # tensor).  Off by default - a normal build never builds or ships this test hook.
        self.selftest = False
        build_selftest = os.environ.get('PYTTN_BUILD_SELFTEST')
        if build_selftest is not None:
            if build_selftest.lower() in ('true', '1', 't'):
                self.selftest = True

class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        # Must be in this form due to bug in .resolve() only fixed in Python 3.10+
        ext_fullpath = Path.cwd() / self.get_ext_fullpath(ext.name)
        extdir = ext_fullpath.parent.resolve()
        self.parallel = ext.parallel

        debug = int(os.environ.get("DEBUG", 0)) if self.debug is None else self.debug
        cfg = "Debug" if debug else "Release"

        cmake_generator = os.environ.get("CMAKE_GENERATOR", "")

        cmake_args = [
            "-DBUILD_SRC=OFF",
            "-DBUILD_TESTS=OFF",
            "-DBUILD_PYTHON_BINDINGS=ON",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}{os.sep}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={cfg}",  # not used on MSVC, but no harm
        ]

        if ext.openmp:
            cmake_args.append("-DUSE_OPENMP=ON")
            print("building with OpenMP")
        else:
            cmake_args.append("-DUSE_OPENMP=OFF")

        if ext.cuda:
            cmake_args.append("-DUSE_CUDA=ON")
            print("building with CUDA")
        else:
            cmake_args.append("-DUSE_CUDA=OFF")

        if ext.cuda_arch is not None:
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={ext.cuda_arch}")
            print(f"building for CUDA architecture(s): {ext.cuda_arch}")

        if ext.selftest:
            cmake_args.append("-DPYTTN_BUILD_SELFTEST=ON")
            print("building the opt-in pyttn._linalg_selftest module")
        else:
            cmake_args.append("-DPYTTN_BUILD_SELFTEST=OFF")

        if ext.cxx_compiler_path is not None:
            cmake_args.append(f"-DCMAKE_CXX_COMPILER={ext.cxx_compiler_path}")
            print(f"building with {ext.cxx_compiler_path}")

        build_args = []
        # Adding CMake arguments set as environment variable
        if "CMAKE_ARGS" in os.environ:
            cmake_args += [item for item in os.environ["CMAKE_ARGS"].split(" ") if item]

        # In this example, we pass in the version to C++. You might not need to.
        cmake_args += [f"-DEXAMPLE_VERSION_INFO={self.distribution.get_version()}"]

        if self.compiler.compiler_type != "msvc":
            if not cmake_generator or cmake_generator == "Ninja":
                if _ninja_import:

                    ninja_executable_path = Path(ninja.BIN_DIR) / "ninja"
                    cmake_args += [
                        "-GNinja",
                        f"-DCMAKE_MAKE_PROGRAM:FILEPATH={ninja_executable_path}",
                    ]
        else:
            # Single config generators are handled "normally"
            single_config = any(x in cmake_generator for x in {"NMake", "Ninja"})

            if not single_config:
                cmake_args += [
                    f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}"
                ]
                build_args += ["--config", cfg]

        if sys.platform.startswith("darwin"):
            # Cross-compile support for macOS - respect ARCHFLAGS if set
            archs = re.findall(r"-arch (\S+)", os.environ.get("ARCHFLAGS", ""))
            if archs:
                cmake_args += ["-DCMAKE_OSX_ARCHITECTURES={}".format(";".join(archs))]

        if self.parallel is not None:
            # CMake 3.12+ only.
            build_args += ["-j %d"%(self.parallel)]

        build_temp = Path(self.build_temp) / ext.name

        if ext.rebuild:
            if not build_temp.exists():
                build_temp.mkdir(parents=True)   
                
            subprocess.run(
                ["cmake", ext.sourcedir, *cmake_args], cwd=build_temp, check=True
            )
            subprocess.run(
                ["cmake", "--build", ".", *build_args], cwd=build_temp, check=True
            )

            subprocess.run(
                ["cmake", "--build", ".", "--target", "install"], cwd=build_temp, check=True
            )

        built_module = extdir / "ttnpp.so"
        in_tree_module = Path.cwd() / "pyttn" / "ttnpp.so"
        source_module = built_module if built_module.exists() else in_tree_module
        if source_module.exists():
            ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_module, ext_fullpath)


setup(
    name="pyttn",
    version=__version__,
    author="Lachlan Lindoy",
    author_email="lachlan.lindoy@npl.co.uk",
    description="python bindings of ttnpp using pybind11",
    long_description="",
    ext_modules=[CMakeExtension("pyttn.ttnpp")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
    extras_require={},
    python_requires=">=3.7",
    include_package_data=True,
    packages=find_packages(include=["pyttn", "pyttn.*"]) + _addon_packages_,
    package_dir=_addon_package_dir_,
)
