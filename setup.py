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


# A CMakeExtension needs a sourcedir instead of a file list.
# The name must be the _single_ output extension from the CMake build.
# If you need multiple extensions, see scikit-build.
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
        parallel=4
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

        # Overrides CMAKE_CUDA_ARCHITECTURES (e.g. "86" or "75;80;86") - if unset, CMakeLists.txt's
        # own default applies ("native": auto-detect the local GPU on CMake >=3.24, otherwise a
        # fixed multi-arch fallback list). Set this to a specific architecture (or list) to speed
        # up local builds further, or to a semicolon-separated list to build a portable wheel for
        # multiple/absent GPUs (e.g. CI runners with no GPU visible at configure time).
        self.cuda_arch = os.environ.get('PYTTN_CUDA_ARCH')

class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        # Must be in this form due to bug in .resolve() only fixed in Python 3.10+
        ext_fullpath = Path.cwd() / self.get_ext_fullpath(ext.name)
        extdir = ext_fullpath.parent.resolve()
        self.parallel = ext.parallel

        # Using this requires trailing slash for auto-detection & inclusion of
        # auxiliary "native" libs

        debug = int(os.environ.get("DEBUG", 0)) if self.debug is None else self.debug
        cfg = "Debug" if debug else "Release"

        # CMake lets you override the generator - we need to check this.
        # Can be set with Conda-Build, for example.
        cmake_generator = os.environ.get("CMAKE_GENERATOR", "")

        # Set Python_EXECUTABLE instead if you use PYBIND11_FINDPYTHON
        # EXAMPLE_VERSION_INFO shows you how to pass a value into the C++ code
        # from Python.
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
            print("building with OpenMP")
        else:
            cmake_args.append("-DUSE_CUDA=OFF")

        if ext.cuda_arch is not None:
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={ext.cuda_arch}")
            print(f"building for CUDA architecture(s): {ext.cuda_arch}")

        if ext.cxx_compiler_path is not None:
            cmake_args.append(f"-DCMAKE_CXX_COMPILER={ext.cxx_compiler_path}")
            print(f"building with {ext.cxx_compiler_path}")

        build_args = []
        # Adding CMake arguments set as environment variable
        # (needed e.g. to build for ARM OSx on conda-forge)
        if "CMAKE_ARGS" in os.environ:
            cmake_args += [item for item in os.environ["CMAKE_ARGS"].split(" ") if item]

        # In this example, we pass in the version to C++. You might not need to.
        cmake_args += [f"-DEXAMPLE_VERSION_INFO={self.distribution.get_version()}"]

        if self.compiler.compiler_type != "msvc":
            # Using Ninja-build since it a) is available as a wheel and b)
            # multithreads automatically. MSVC would require all variables be
            # exported for Ninja to pick it up, which is a little tricky to do.
            # Users can override the generator with CMAKE_GENERATOR in CMake
            # 3.15+.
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

            # CMake allows an arch-in-generator style for backward compatibility
            #contains_arch = any(x in cmake_generator for x in {"ARM", "Win64"})

            # Specify the arch if using MSVC generator, but only if it doesn't
            # contain a backward-compatibility arch spec already in the
            # generator name.
            #if not single_config and not contains_arch:
            #    cmake_args += ["-A", PLAT_TO_CMAKE[self.plat_name]]

            # Multi-config generators have a different way to specify configs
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

        # The project install rule intentionally keeps the historical
        # in-tree ``pyttn/ttnpp.so`` name, while setuptools asks for the
        # interpreter ABI-qualified extension path during wheel/editable
        # builds.  Bridge the two locations *unconditionally* here (not only
        # when ext_fullpath is missing): a previous ``if not
        # ext_fullpath.exists()`` guard meant every build after the first
        # one silently skipped this copy, leaving a stale ABI-tagged binary
        # in place no matter how many times the native side was rebuilt.
        # Always refreshing keeps the two locations in sync; imports and the
        # CMake install layout remain unchanged.
        built_module = extdir / "ttnpp.so"
        in_tree_module = Path.cwd() / "pyttn" / "ttnpp.so"
        source_module = built_module if built_module.exists() else in_tree_module
        if source_module.exists():
            ext_fullpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_module, ext_fullpath)

# The information here can also be placed in setup.cfg - better separation of
# logic and declaration, and simpler if you include description/version in a file.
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
    packages=find_packages(),
)
