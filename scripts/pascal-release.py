"""Build and package the x64 Tesla P100 release on GitHub-hosted runners."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


WINDOWS = os.name == "nt"
PLATFORM = "windows" if WINDOWS else "linux"
EXE = ".exe" if WINDOWS else ""
TOOLS = ("llama-cli", "llama-server", "llama-bench", "llama-quantize", "llama-perplexity", "test-p100")
CUDA = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "pascal-cuda-12.9.1"
BUILD = Path("build-p100-release")
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFEST_SHA256 = "8335301010b0023ee1ff61eb11e2600ca62002d76780de4089011ad77e0c7630"


def fetch(name, digest, output):
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors",
                    "-o", output, REDIST + name], check=True)
    sha = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")


def install():
    # Pin the NVIDIA release manifest and validate every archive before extraction.
    CUDA.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "cuda.json"
        fetch("redistrib_12.9.1.json", MANIFEST_SHA256, manifest)
        packages = json.loads(manifest.read_text(encoding="utf-8"))
        for name in ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvml_dev",
                     "cuda_cuobjdump", "libcublas"):
            entry = packages[name][PLATFORM + "-x86_64"]
            archive = Path(tmp) / Path(entry["relative_path"]).name
            print(f"Installing {archive.name}", flush=True)
            fetch(entry["relative_path"], entry["sha256"], archive)
            # Windows ships bsdtar with ZIP support. Linux packages are tar.xz.
            subprocess.run(["tar", "-xf", archive, "--strip-components=1", "-C", CUDA], check=True)
            archive.unlink()
    if not WINDOWS:
        (CUDA / "lib64").symlink_to("lib", target_is_directory=True)


def build():
    nvcc = CUDA / "bin" / ("nvcc" + EXE)
    version = subprocess.check_output([nvcc, "--version"], text=True)
    print(version)
    if "release 12.9," not in version:
        raise RuntimeError("Expected CUDA 12.9")
    os.environ["CUDA_PATH"] = str(CUDA)
    os.environ["PATH"] = str(CUDA / "bin") + os.pathsep + os.environ["PATH"]
    options = [
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=ON",
        "-DGGML_CUDA=ON", "-DGGML_CUDA_FA=ON", "-DGGML_CUDA_NCCL=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=60-real", f"-DCMAKE_CUDA_COMPILER={nvcc.as_posix()}",
        f"-DCUDAToolkit_ROOT={CUDA.as_posix()}", "-DLLAMA_BUILD_TESTS=ON",
        "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF",
    ]
    if WINDOWS:
        options += ["-DLLAMA_BUILD_BORINGSSL=ON",
                    "-DBORINGSSL_GIT=https://github.com/google/boringssl.git"]
    else:
        options += ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN"]
    subprocess.run(["cmake", "-S", ".", "-B", BUILD, "-G", "Ninja", *options], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--parallel", "4", "--target",
                    "ggml-cuda", *TOOLS], check=True)


def package():
    binaries = BUILD / "bin"
    name = f"llama-p100-sm60-cu129-{PLATFORM}-x64"
    stage = BUILD / name
    stage.mkdir()
    for tool in TOOLS:
        shutil.copy2(binaries / (tool + EXE), stage)
    for lib in binaries.glob("*.dll" if WINDOWS else "*.so*"):
        shutil.copy2(lib, stage, follow_symlinks=False)
    for backend in ("cuda", "cpu"):
        plugin = stage / (f"ggml-{backend}.dll" if WINDOWS else f"libggml-{backend}.so")
        if not plugin.is_file():
            raise FileNotFoundError(plugin)
        if backend == "cuda":
            dump = CUDA / "bin" / ("cuobjdump" + EXE)
            images = subprocess.check_output([dump, "--list-elf", plugin], text=True)
            if "sm_60" not in images or "sm_61" in images:
                raise RuntimeError("CUDA backend must target SM 6.0")
            print("Verified sm_60 in", plugin)
    for lib in ("cudart", "cublas", "cublasLt"):
        runtime = CUDA / "bin" / f"{lib}64_12.dll" if WINDOWS else CUDA / "lib" / f"lib{lib}.so.12"
        shutil.copy2(runtime, stage)
    shutil.copy2(CUDA / "LICENSE", stage / "LICENSE-CUDA")
    shutil.copy2("LICENSE", stage)
    shutil.copytree("licenses", stage / "licenses")
    shutil.copy2("docs/pascal.md", stage / "pascal.md")
    if WINDOWS:
        shutil.copy2(BUILD / "_deps/boringssl-src/LICENSE", stage / "LICENSE-BoringSSL")

    # No NVIDIA hardware is required to load the CLI with dynamically loaded backends.
    subprocess.run([(stage / ("test-p100" + EXE)).resolve(), "--host"], cwd=stage, check=True, timeout=90)
    for tool in ("llama-server", "llama-bench"):
        help_text = subprocess.check_output([(stage / (tool + EXE)).resolve(), "--help"],
                                            cwd=stage, stderr=subprocess.STDOUT, timeout=90)
        if b"--kv-q8-layers" not in help_text:
            raise RuntimeError(f"{tool} is missing Pascal cache options")
    Path("release").mkdir(exist_ok=True)
    if WINDOWS:
        shutil.make_archive("release/" + name, "zip", BUILD, name)
    else:
        with tarfile.open("release/" + name + ".tar.gz", "w:gz", compresslevel=3) as archive:
            archive.add(stage, arcname=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["install", "build", "package"])
    args = parser.parse_args()
    {"install": install, "build": build, "package": package}[args.step]()
