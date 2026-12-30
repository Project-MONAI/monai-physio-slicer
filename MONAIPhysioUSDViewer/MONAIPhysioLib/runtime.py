# SPDX-License-Identifier: Apache-2.0
"""Select Slicer's interpreter and protect bundled packages during setup."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any, Callable, Optional


# Each extension release is tied to the one MONAI-Physio release it was
# written and tested against; its API can change between releases.
MONAI_PHYSIO_VERSION = "2026.12.1"
REQUIREMENT = f"monai-physio=={MONAI_PHYSIO_VERSION}"

# First PyTorch that MONAI-Physio cannot use: 2.16 removed torch.jit.script,
# which torch-geometric (2.8.1 and older) calls on import. MONAI-Physio
# declares this limit too; it is checked here before anything is installed.
TORCH_LIMIT = "2.16"

# PyTorch builds published on download.pytorch.org for CPython 3.12 (Windows
# and Linux): version -> (matching torchvision, computation backends). CUDA
# 12.8+ builds are needed for RTX 50 / Blackwell GPUs; cu128 stops at 2.11.
TORCH_BUILDS = {
    "2.10.0": ("0.25.0", ("cu126", "cu128", "cu130", "cpu")),
    "2.11.0": ("0.26.0", ("cu126", "cu128", "cu130", "cpu")),
    "2.12.1": ("0.27.1", ("cu126", "cu130", "cu132", "cpu")),
    "2.13.0": ("0.28.0", ("cu126", "cu130", "cu132", "cpu")),
    "2.14.1": ("0.29.1", ("cu126", "cu130", "cu132", "cpu")),
}
# Builds with a prebuilt torch-scatter (cp312) on data.pyg.org, which names
# its pages by minor version. Others need torch-scatter built from source.
TORCH_SCATTER_WHEELS = {
    "2.10": ("cu126", "cu128", "cpu"),
    "2.11": ("cu126", "cu128", "cpu"),
    "2.12": ("cu126", "cpu"),
}
# Assets of this extension's GitHub release, shared with the sample data.
RELEASE_URL = (
    "https://github.com/Project-MONAI/monai-physio-slicer/releases/download/Data"
)
# torch-scatter 2.1.2 wheels built for this extension where data.pyg.org has
# none (CPython 3.12, Windows x64 only), named like PyG's: 2.1.2+pt214cu132.
RELEASE_TORCH_SCATTER_WHEELS = {
    "2.12": ("cu130", "cu132"),
    "2.13": ("cu130", "cu132", "cpu"),
    "2.14": ("cu130", "cu132", "cpu"),
}


def monai_physio_problem() -> Optional[str]:
    """Why the installed MONAI-Physio cannot run the workers, or None."""
    from packaging.version import Version

    try:
        version = importlib.metadata.version("monai-physio")
    except importlib.metadata.PackageNotFoundError:
        return (
            "MONAI-Physio is not installed. Click the 'Set up MONAI-Physio' "
            "button at the top of the module first."
        )
    if Version(version) != Version(MONAI_PHYSIO_VERSION):
        return (
            f"MONAI-Physio {version} is installed; these modules need "
            f"{MONAI_PHYSIO_VERSION}. Click the 'Set up MONAI-Physio' button at "
            "the top of the module to install it."
        )
    return None


def monai_physio_update() -> str:
    """What setup does to an installed MONAI-Physio of another version, as a
    sentence for its confirmation; empty when there is nothing to replace."""
    try:
        version = importlib.metadata.version("monai-physio")
    except importlib.metadata.PackageNotFoundError:
        return ""
    if version == MONAI_PHYSIO_VERSION:
        return ""
    return f"MONAI-Physio {version} is updated to {MONAI_PHYSIO_VERSION}. "


def installed_torch() -> Optional[str]:
    """Installed PyTorch version with its build label, e.g. 2.10.0+cu126."""
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_choices() -> list[tuple[str, str]]:
    """(label, build) pairs for the PyTorch menu, newest first."""
    choices = []
    for version in sorted(TORCH_BUILDS, key=lambda v: tuple(map(int, v.split("."))),
                          reverse=True):
        for backend in TORCH_BUILDS[version][1]:
            if backend == "cpu":
                label = f"{version} CPU only"
            else:
                cuda = f"{backend[2:-1]}.{backend[-1]}"
                label = f"{version} CUDA {cuda}"
                if cuda in ("12.8", "13.0", "13.2"):
                    label += ", RTX 50 / Blackwell"
            if not has_torch_scatter_wheel(f"{version}+{backend}"):
                label += ", no prebuilt torch-scatter"
            choices.append((label, f"{version}+{backend}"))
    return choices


def _pyg_page(build: str) -> tuple[str, str]:
    """(minor version, backend) naming the data.pyg.org page for a build."""
    version, _, backend = build.partition("+")
    return ".".join(version.split(".")[:2]), backend


def release_torch_scatter_wheel(build: str) -> Optional[str]:
    """URL of this extension's torch-scatter wheel for a build, if one exists.

    Installed by exact URL, never through a find-links listing, so pip
    cannot pick a wheel built for another PyTorch.
    """
    minor, backend = _pyg_page(build)
    if (
        sys.platform != "win32"
        or sys.version_info[:2] != (3, 12)
        or backend not in RELEASE_TORCH_SCATTER_WHEELS.get(minor, ())
    ):
        return None
    tag = f"pt{minor.replace('.', '')}{backend}"
    return f"{RELEASE_URL}/torch_scatter-2.1.2+{tag}-cp312-cp312-win_amd64.whl"


def has_torch_scatter_wheel(build: str) -> bool:
    minor, backend = _pyg_page(build)
    return (
        backend in TORCH_SCATTER_WHEELS.get(minor, ())
        or release_torch_scatter_wheel(build) is not None
    )


def install_torch_scatter(
    build: str, force: bool = False, log: Callable[[str], Any] = print
) -> bool:
    """Install torch-scatter for a PyTorch build from its prebuilt wheel.

    Uses PyTorch Geometric's wheel index, or else this extension's release
    asset. pip would otherwise compile it from source, which needs a
    compiler and a CUDA toolkit matching PyTorch. Returns False when no
    wheel exists.
    """
    import slicer

    minor, backend = _pyg_page(build)
    flags = ["--force-reinstall", "--no-cache-dir", "--no-deps"] if force else []
    release = release_torch_scatter_wheel(build)
    try:
        if backend in TORCH_SCATTER_WHEELS.get(minor, ()) or release is None:
            slicer.util.pip_install([
                "torch-scatter", "--only-binary", "torch-scatter",
                "-f", f"https://data.pyg.org/whl/torch-{minor}.0+{backend}.html",
                *flags,
            ])
        else:
            log(f"Installing torch-scatter for PyTorch {build} from {release}")
            slicer.util.pip_install([release, *(flags or ["--no-deps"])])
    except Exception:
        log(
            f"No prebuilt torch-scatter for PyTorch {build}: MONAI-Physio's "
            "motion network (PhysicsNeMo) needs torch-scatter built for this "
            "PyTorch (a compiler and matching CUDA toolkit)."
        )
        return False
    log(f"Installed torch-scatter for PyTorch {build}.")
    return True


def _torch_install_arguments(build: str) -> tuple[str, str, str]:
    version, _, backend = build.partition("+")
    if version not in TORCH_BUILDS or backend not in TORCH_BUILDS[version][1]:
        raise ValueError(f"Unknown PyTorch build: {build}")
    return version, TORCH_BUILDS[version][0], backend


def install_torch(build: str, log: Callable[[str], Any] = print) -> None:
    """Replace Slicer's PyTorch with the given build, e.g. 2.11.0+cu128.

    Uses the PyTorch extension's light-the-torch installer when the extension
    is installed, otherwise pip with the PyTorch wheel index. --force-reinstall
    and --no-cache-dir make a backend-only change (cu126 -> cu128 of the same
    version) actually happen; --no-deps keeps that forced step from
    reinstalling Slicer's numpy, and a normal second pass then adds any new
    dependencies. torch-scatter is compiled against one PyTorch, so it is
    replaced from PyTorch Geometric's prebuilt wheels when one exists.
    """
    import slicer

    version, torchvision, backend = _torch_install_arguments(build)
    if "torch" in sys.modules:
        raise RuntimeError(
            "PyTorch is already loaded in this Slicer session, so its files "
            "cannot be replaced. Restart Slicer and change PyTorch before "
            "using modules that load it."
        )
    packages = [f"torch=={version}", f"torchvision=={torchvision}"]
    forced = ["--force-reinstall", "--no-cache-dir", "--no-deps"]
    try:
        import PyTorchUtils
    except ImportError:
        PyTorchUtils = None
    if PyTorchUtils is not None:
        log(f"Installing PyTorch {build} with the PyTorch extension...")
        logic = PyTorchUtils.PyTorchUtilsLogic()
        try:
            import light_the_torch._patch  # noqa: F401
        except ImportError:
            logic._installLightTheTorch()
        backend_arg = f"--pytorch-computation-backend={backend}"
        for extra in (forced, []):
            slicer.util._executePythonModule(
                "light_the_torch", ["install", *packages, backend_arg, *extra]
            )
    else:
        log(
            f"Installing PyTorch {build} with pip (install the PyTorch "
            "extension to have Slicer manage PyTorch builds)..."
        )
        index = ["--extra-index-url", f"https://download.pytorch.org/whl/{backend}"]
        local = [f"torch=={version}+{backend}", f"torchvision=={torchvision}+{backend}"]
        for extra in (forced, []):
            slicer.util.pip_install([*local, *index, *extra])
    install_torch_scatter(build, force=True, log=log)


def python_slicer() -> Path:
    """Locate Slicer's Python launcher without substituting another Python."""
    import slicer

    name = "PythonSlicer.exe" if sys.platform == "win32" else "PythonSlicer"
    candidates = [
        Path(slicer.app.slicerHome) / "bin" / name,
        Path(slicer.app.applicationDirPath()) / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "PythonSlicer was not found in this Slicer installation. "
        "Reinstall Slicer or use a standard Slicer build."
    )


def kill_worker(process: Any) -> None:
    """Kill a worker's QProcess and every process below it.

    PythonSlicer is a launcher: the Python that does the work is a child
    process, which outlives it, and may have started processes of its own.
    """
    try:
        import psutil  # Installed with MONAI-Physio, unless its setup was interrupted.
    except ImportError:
        process.kill()
        return

    def suspend(parent: Any) -> list[Any]:
        """Suspend a process and those below it, and return those below it.

        A suspended process cannot start another one that would be missed.
        """
        try:
            parent.suspend()
            children = parent.children()
        except psutil.Error:  # It has just ended.
            return []
        return children + [p for child in children for p in suspend(child)]

    below = []
    pid = process.processId()
    if pid:  # 0 while none runs; to psutil that is a process of the system
        try:
            below = suspend(psutil.Process(pid))
        except psutil.Error:
            pass
    # The launcher first: it would pass on the exit code of its child.
    process.kill()
    for child in below:
        try:
            child.kill()
        except psutil.Error:
            pass
    # Windows cannot delete the worker's files before the processes are gone.
    psutil.wait_procs(below, timeout=3)


def bundled_constraints() -> list[str]:
    """Constrain existing numerical packages; refuse ambiguous VTK installs.

    These constraints protect versions already supplied by the application,
    rather than imposing an extension-specific VTK/NumPy version. pip cannot
    safely resolve VTK if the bundled build has no distribution metadata.
    PyTorch is kept at the installed version, or below TORCH_LIMIT when pip
    is to choose one; an installed PyTorch at or above the limit is refused.
    """
    from packaging.version import Version

    if sys.version_info < (3, 11):
        raise RuntimeError(
            "MONAI-Physio requires Python 3.11 or newer. This Slicer uses "
            f"Python {sys.version_info.major}.{sys.version_info.minor}. "
            "Use a compatible Slicer build."
        )
    import numpy as np
    import vtk

    constraints = []
    for name in ("numpy", "vtk", "itk", "SimpleITK", "torch"):
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name in {"numpy", "vtk"}:
                raise RuntimeError(
                    f"Slicer's bundled {name} has no pip distribution metadata. "
                    "Automatic dependency installation cannot protect it. "
                    "This Slicer build is not supported."
                ) from None
            if name == "torch":
                constraints.append(f"torch<{TORCH_LIMIT}")
            continue
        if name == "torch" and Version(version) >= Version(TORCH_LIMIT):
            raise RuntimeError(
                f"PyTorch {version} is installed; MONAI-Physio needs a version "
                f"below {TORCH_LIMIT}. Pick a build in the PyTorch menu and run "
                "setup again."
            )
        loaded_version = {
            "numpy": np.__version__,
            "vtk": vtk.vtkVersion.GetVTKVersion(),
        }.get(name)
        if loaded_version and loaded_version.split("+")[0] != version.split("+")[0]:
            raise RuntimeError(
                f"Loaded {name} ({loaded_version}) differs from pip metadata "
                f"({version}). Restart Slicer."
            )
        constraints.append(f"{name}=={version}")
    return constraints


def requirements_of(
    distribution: str, skip: tuple[str, ...] = (), unpin: tuple[str, ...] = ()
) -> list[str]:
    """Installed distribution's requirements that apply to this environment.

    Extras are left out. Names in skip are dropped; names in unpin keep only
    the project name, so protected packages are governed by constraints alone.
    """
    from packaging.requirements import Requirement

    importlib.invalidate_caches()
    result = []
    for text in importlib.metadata.requires(distribution) or []:
        requirement = Requirement(text)
        name = requirement.name.lower().replace("_", "-")
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        if name in skip:
            continue
        result.append(requirement.name if name in unpin else text.split(";")[0].strip())
    return result


def install_monai_physio(
    constraints: Path, install: Callable[[list[str]], Any]
) -> None:
    """Install MONAI-Physio while keeping antspyx from fighting Slicer's NumPy.

    antspyx declares numpy<2.4 and scipy<1.16, which cannot hold with a
    Slicer whose NumPy is newer; pip then backtracks into scipy source builds
    and fails. antspyx runs on the newer NumPy, so it is installed without
    dependency resolution and its remaining requirements are added directly.
    """
    base = ["-c", str(constraints)]
    install([*base, REQUIREMENT, "--no-deps"])
    others = requirements_of("monai-physio", skip=("antspyx",))
    install([*base, *others])
    ants = next(
        (r for r in importlib.metadata.requires("monai-physio") or []
         if r.lower().startswith("antspyx")),
        "antspyx",
    ).split(";")[0].strip()
    install([*base, ants, "--no-deps"])
    install([*base, *requirements_of("antspyx", unpin=("numpy", "scipy"))])


# MONAI-Physio's extras the aortic flow needs: "aorta" (scikit-image) includes
# "netgen" (netgen-mesher, which meshes the lumen and wall).
FLOW_EXTRAS = ("aorta", "netgen")


def extra_requirements(distribution: str, extras: tuple[str, ...]) -> list[str]:
    """Requirements an installed distribution adds for the given extras.

    The distribution's own extras (e.g. monai-physio[netgen] inside [aorta])
    are left out: list every extra needed instead.
    """
    from packaging.requirements import Requirement

    importlib.invalidate_caches()
    own = distribution.lower().replace("_", "-")
    result = []
    for text in importlib.metadata.requires(distribution) or []:
        requirement = Requirement(text)
        if requirement.marker is None or requirement.name.lower() == own:
            continue
        if any(requirement.marker.evaluate({"extra": e}) for e in extras):
            result.append(text.split(";")[0].strip())
    return result


def cuda_major(torch_build: Optional[str]) -> Optional[str]:
    """CUDA major version of a PyTorch build label (2.14.1+cu132 -> 13), or None."""
    backend = (torch_build or "").partition("+")[2]
    if not backend.startswith("cu") or len(backend) < 4:
        return None
    return backend[2:-1]


def flow_dependency_problem(needs_cudss: bool = True) -> Optional[str]:
    """Why the aortic flow cannot run with the installed packages, or None.

    Checks package metadata only, so nothing that loads PyTorch is imported.
    cuDSS may also be given by the CUDSS_LIBRARY environment variable, as
    MONAI-Physio's WarpCuDssFactor reads it.
    """
    import os

    missing = []
    for name in ("scikit-image", "netgen-mesher"):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    if needs_cudss and not os.environ.get("CUDSS_LIBRARY"):
        found = False
        for name in ("nvidia-cudss-cu12", "nvidia-cudss-cu13"):
            try:
                importlib.metadata.version(name)
                found = True
            except importlib.metadata.PackageNotFoundError:
                pass
        if not found:
            missing.append("NVIDIA cuDSS")
    if not missing:
        return None
    return (
        f"The aortic flow needs {', '.join(missing)}. Click 'Set up "
        "MONAI-Physio for Flow Simulation' to install them."
    )


def flow_requirements(torch_build: Optional[str]) -> list[str]:
    """Packages the aortic flow adds to an installed MONAI-Physio.

    These are MONAI-Physio's aorta extra (scikit-image and netgen-mesher, which
    is LGPL-2.1 and bundles OpenCASCADE) and NVIDIA cuDSS for the PyTorch
    build's CUDA version.
    """
    return [
        *extra_requirements("monai-physio", FLOW_EXTRAS),
        f"nvidia-cudss-cu{cuda_major(torch_build)}",
    ]


# MONAI-Physio's extra with the USD viewer's packages (Newton, pyglet and
# imgui-bundle) for its OpenGL renderer.
VIEW_EXTRAS = ("view",)


def missing_view_requirements() -> list[str]:
    """Requirements of the USD viewer that the installed packages do not meet."""
    from packaging.requirements import Requirement

    missing = []
    for text in extra_requirements("monai-physio", VIEW_EXTRAS):
        requirement = Requirement(text)
        try:
            version = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(text)
            continue
        if not requirement.specifier.contains(version, prereleases=True):
            missing.append(text)
    return missing


def view_dependency_problem() -> Optional[str]:
    """Why the USD viewer cannot start with the installed packages, or None."""
    problem = monai_physio_problem()
    if problem:
        return problem
    missing = missing_view_requirements()
    if not missing:
        return None
    return (
        f"The USD viewer needs {', '.join(missing)}. Click 'Set up MONAI-Physio "
        "USD Viewer' at the top of the module to install them."
    )


def _start_view_command(
    arguments: list[str], output: IO[bytes]
) -> subprocess.Popen[bytes]:
    """Start MONAI-Physio's viewer command as a process of its own.

    The process is not tied to Slicer: it goes on when Slicer closes. Its
    messages go to output, a file rather than a pipe for that reason.
    """
    import slicer

    return subprocess.Popen(
        [str(python_slicer()), "-u", "-m", "monai_physio.cli.view", *arguments],
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
        env=slicer.util.startupEnvironment(),
        # The viewer saves its window layout (imgui.ini) in its folder.
        cwd=slicer.app.temporaryPath,
        # Slicer has no console, so Windows would open one for the viewer.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def start_viewer(usd: Path, output: IO[bytes]) -> subprocess.Popen[bytes]:
    """Open a USD file in MONAI-Physio's viewer, which stays open when Slicer
    closes."""
    return _start_view_command([str(usd.resolve()), "--play"], output)


def start_preparation(output: IO[bytes]) -> subprocess.Popen[bytes]:
    """Prepare the viewer for a quick start, without a window.

    The process compiles the GPU kernels that are not compiled yet, reads the
    viewer's files, so that Windows has them in memory, and ends.
    """
    return _start_view_command(["--prepare"], output)


def preparation_problem(
    process: subprocess.Popen[bytes], output: IO[bytes]
) -> Optional[str]:
    """Why an ended start_preparation() process failed, or None."""
    if process.returncode == 0:
        return None
    output.seek(0)
    message = output.read().decode("utf-8", "replace").strip()
    return message or f"exit code {process.returncode}"


def prepare_viewer(log: Callable[[str], Any] = print) -> None:
    """Prepare the viewer and wait for it; a failure is only logged.

    The command has a time limit of its own, so the wait ends.
    """
    import qt
    import slicer

    log(
        "Preparing the USD viewer. This can take a minute; Slicer waits until it "
        "is done."
    )
    try:
        with tempfile.TemporaryFile() as output, slicer.util.WaitCursor():
            process = start_preparation(output)
            while process.poll() is None:
                # Keep the windows drawn, but start nothing else meanwhile.
                slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)
                time.sleep(0.05)
            problem = preparation_problem(process, output)
    except Exception as exc:
        problem = str(exc)
    if problem:
        log(
            "The USD viewer could not be prepared, so its first start may take "
            f"longer: {problem}"
        )
    else:
        log("The USD viewer is prepared.")


def ensure_native_dependencies(
    torch_build: Optional[str] = None,
    log: Callable[[str], Any] = print,
    flow: bool = False,
    view: bool = False,
) -> bool:
    """Offer Slicer's standard dependency installation only on user action.

    torch_build, when it differs from the installed PyTorch, replaces PyTorch
    first (see install_torch); MONAI-Physio is then constrained to it.
    flow also installs the aortic flow's packages (see flow_requirements) under
    the same constraints; it needs a CUDA 12 or 13 PyTorch, which is checked
    before anything is installed. view also installs the USD viewer's packages
    and prepares the viewer (see prepare_viewer), whose failure is only logged.
    Returns False when the user declines.
    No setup runs at import or module discovery. Tests never install packages.
    Dependency conflicts remain errors; protected constraints are not relaxed.
    """
    import slicer

    if slicer.app.testingEnabled():
        return False
    target = torch_build or installed_torch()
    if flow and cuda_major(target) not in ("12", "13"):
        raise RuntimeError(
            f"PyTorch {target or '(not installed)'} is not a CUDA 12 or 13 "
            "build, and NVIDIA publishes cuDSS only for those. Pick a CUDA build "
            "in the PyTorch menu and run setup again."
        )
    if torch_build and torch_build != installed_torch():
        if not slicer.util.confirmYesNoDisplay(
            f"Replace PyTorch {installed_torch() or '(not installed)'} with "
            f"{torch_build}? This downloads several GB and needs a Slicer "
            "restart afterwards.",
            windowTitle="MONAI Physio setup",
        ):
            return False
        install_torch(torch_build, log)
    else:
        # Keep the installed PyTorch; avoid a torch-scatter source build.
        current = installed_torch()
        try:
            importlib.metadata.version("torch-scatter")
        except importlib.metadata.PackageNotFoundError:
            if current and "+" in current:
                install_torch_scatter(current, log=log)
    constraints = bundled_constraints()
    with tempfile.TemporaryDirectory(prefix="slicer-physio-setup-") as work:
        path = Path(work) / "constraints.txt"
        path.write_text("\n".join(constraints) + "\n", encoding="utf-8")
        if not slicer.util.confirmYesNoDisplay(
            "Install MONAI-Physio and its dependencies into Slicer's Python? "
            "This includes the AI stack and can be a large installation. "
            + monai_physio_update()
            + (
                "The flow simulation adds scikit-image, netgen-mesher (LGPL-2.1, "
                "bundles OpenCASCADE) and NVIDIA cuDSS. " if flow else ""
            )
            + (
                "The USD viewer adds Newton, pyglet and imgui-bundle, and its "
                "GPU kernels are compiled afterwards. "
                if view else ""
            )
            + "Existing numerical package versions will be constrained.",
            windowTitle="MONAI Physio setup",
        ):
            return False
        install_monai_physio(path, slicer.util.pip_install)
        packages = flow_requirements(installed_torch()) if flow else []
        if view:
            packages += extra_requirements("monai-physio", VIEW_EXTRAS)
        if packages:
            log(f"Installing {', '.join(packages)}...")
            slicer.util.pip_install(["-c", str(path), *packages])
    if view:
        prepare_viewer(log)
    return True
