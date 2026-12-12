"""Where the external binaries come from: ffmpeg and ffprobe, where a
build dropped into the av1q folder outranks PATH, and the tool binaries
under <repo>/tools (FFVship, SvtAv1EncApp, and an ffmpeg that scores
VMAF on an NVIDIA card), each downloaded at a pinned version on the
first run that finds none."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .ui import DIM, RESET, label as stage_label
from .util import run_cmd, suppress_win_error_dialog

# core/ sits one level below the repo root, where the launchers and the
# tools/ directory live.
_ROOT = Path(__file__).resolve().parent.parent

_ffvship_exe = False  # False = not probed yet; None = probed, absent
_vmaf_cuda_exe = False  # False = not looked for yet; None = absent
_ff_pair = None  # memo: (ffmpeg, ffprobe) commands, resolved once
_ff_options = None  # memo: option names the resolved ffmpeg takes

# First-run downloads are pinned to the builds this code was tested
# with, and a file is refused unless its SHA-256 matches: a binary that
# will run here must be byte for byte the tested one. Every lookup takes
# a copy already under tools/ or on PATH first, so raising a pin changes
# fresh installs only; delete the old copy to fetch the new one.
_FFVSHIP_VERSION = "v5.1.1"
_FFVSHIP_URL = ("https://codeberg.org/Line-fr/Vship/releases/download/"
                "{version}/FFVship_{vendor}.zip")
_FFVSHIP_SHA256 = {  # per GPU build, keyed the way _gpu_vendor names it
    "nvidia":
        "19bee2924482b4ae7a1939008b5b7fc71c0d827d437522b3a5d982d13e11bc85",
    "amd":
        "cd49e059f428d156ed8a61b213941644dab905edb37ade125a6fbfcb377f4b05",
    "Vulkan":
        "412ebf2be21ad3a3afec191d4156f9d45d00845e01044506703c26d10da3a659",
}
# No official ffmpeg build carries the libvmaf_cuda filter. This one is
# built for av1q from the official sources, Windows only: one static
# program that needs nothing beyond the NVIDIA driver.
_VMAF_CUDA_VERSION = "9.1-r1"
_VMAF_CUDA_URL = ("https://github.com/heyuforia/av1q-gpu-vmaf/releases/"
                  "download/{version}/ffmpeg-vmaf-cuda-{version}-win64.zip")
_VMAF_CUDA_SHA256 = (
    "691e768ea3e271b4746d9318244a7f3099750b35ee0577e6b3eec8b477d6ffc0")
_ENCODER_VERSION = "4.3.1-fgs_hotfix"
_ENCODER_RELEASE = ("https://github.com/nekotrix/SVT-AV1-Essential/"
                    f"releases/tag/v{_ENCODER_VERSION}-Essential")
_ENCODER_URL = ("https://github.com/nekotrix/SVT-AV1-Essential/releases/"
                "download/v{version}-Essential/"
                "SVT-AV1-{version}-Essential-{build}.zip")
# Per platform, in the order tried, each release zip with its hash. The
# Optimized builds use newer CPU instructions and die on older chips, so
# the Generic build follows.
_ENCODER_BUILDS = {
    "win32": (
        ("Windows_Optimized",
         "cf0280116811b876ca644a1a722a1a991d7d09fad64b2c68b85e9d349ec600bb"),
        ("Windows_Generic",
         "f4f381e0919ad2254881fb0f0536d2d579c753334baa761024919ceaf1609e40"),
    ),
    "linux": (
        ("Linux_Optimized",
         "df6c7984439b4efab9f147669abb5988f7ec14dad4e4b187f717072ed5d0b34f"),
        ("Linux_Generic",
         "56f4ec6683946da76a0bbd6106c7e7fb28ebd576fb2eacf1c38b7ba882851852"),
    ),
    "darwin": (
        ("MacOS_Arm_Optimized",
         "75be3fcbd4ebf28099048fdc59d9ac18bcf24c1510d13176b364636376faed5a"),
        ("MacOS_Arm_Generic",
         "947cf9c255dc9ecb99c3cf452ef77c747b95847882772cfa539e1a7f693c920d"),
    ),
}


def _exe_name(stem):
    """`stem` spelled the way this platform names an executable."""
    return f"{stem}.exe" if os.name == "nt" else stem


def _exe_in(directory, name):
    """The `name` executable sitting directly in `directory`, or None.

    Windows requires the .exe suffix to execute at all, so accepting an
    extensionless file there would bless a Linux build extracted by
    mistake: the preflight would pass and the failure would surface as a
    RuntimeError cascade deep in a run instead of "ffmpeg not found".
    """
    exe = directory / _exe_name(name)
    return exe if exe.is_file() else None


def _local_ff_dirs():
    """Folders that may hold a dropped-in ffmpeg build, in priority order.

    The repo root itself (binaries dropped next to the launchers), then
    <repo>/ffmpeg, then <repo>/tools alongside the other vendored
    binaries. The two named folders are searched recursively, shallowest
    first, so an unzipped release with its binaries in bin/ is found
    while a copy sitting directly in the folder still wins. The root is
    NOT recursed: the work folders under it hold whole video libraries.
    """
    yield _ROOT
    for base in (_ROOT / "ffmpeg", _ROOT / "tools"):
        if not base.is_dir():
            continue
        yield base
        yield from sorted(
            (d for d in base.rglob("*") if d.is_dir()),
            key=lambda d: (len(d.parts), d.as_posix()),
        )


def _resolve_ff():
    """(ffmpeg, ffprobe) commands: a local pair when one exists, else the
    bare names for PATH lookup.

    Both come from the same folder or neither does. Pairing a local
    ffmpeg with a PATH ffprobe mixes two builds, and the version skew
    surfaces as parse failures deep in a run instead of as one clear
    error. The bare names are the fallback (never None) so every command
    line stays valid and a missing ffmpeg is reported by the pipeline's
    preflight rather than a traceback.
    """
    global _ff_pair
    if _ff_pair is None:
        _ff_pair = ("ffmpeg", "ffprobe")
        for d in _local_ff_dirs():
            found = (_exe_in(d, "ffmpeg"), _exe_in(d, "ffprobe"))
            if all(found):
                _ff_pair = tuple(str(e) for e in found)
                break
    return _ff_pair


def ffmpeg_exe():
    """The ffmpeg command every call site invokes."""
    return _resolve_ff()[0]


def ffprobe_exe():
    """The ffprobe command every call site invokes."""
    return _resolve_ff()[1]


def local_ffmpeg_dir():
    """Folder the dropped-in ffmpeg came from, or None when the run is
    using the PATH build."""
    exe = _resolve_ff()[0]
    return Path(exe).parent if exe != "ffmpeg" else None


def have_ffmpeg():
    """True when both ffmpeg and ffprobe resolve to something runnable."""
    return all(os.path.isabs(c) or shutil.which(c) for c in _resolve_ff())


def missing_ffmpeg_components(encoders=(), filters=()):
    """Names among `encoders` / `filters` that the resolved ffmpeg build
    lacks, asked of the binary itself (-encoders and -filters list what
    was compiled in; each row is flags, name, description). Raises like
    run_cmd when ffmpeg cannot be executed at all."""
    missing = []
    for flag, wanted in (("-encoders", encoders), ("-filters", filters)):
        if not wanted:
            continue
        out = run_cmd([ffmpeg_exe(), "-hide_banner", flag]).stdout
        present = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 1:
                present.add(parts[1])
        missing += [name for name in wanted if name not in present]
    return missing


def ffmpeg_options():
    """Names, without the dash, of the command-line options the resolved
    ffmpeg build takes, read once from its long help, where each option
    opens a line as '-name[:<stream_spec>] <arg>  description'.

    ffmpeg fails a whole command on an option its build does not know,
    so an option newer than the oldest build this runs on is passed
    only when it is listed here. Empty when ffmpeg cannot run: every
    caller then leaves its option out."""
    global _ff_options
    if _ff_options is None:
        try:
            out = run_cmd([ffmpeg_exe(), "-hide_banner", "-h", "long"]).stdout
        except (OSError, RuntimeError):
            out = ""
        _ff_options = frozenset(
            line.split(None, 1)[0][1:].split("[", 1)[0]
            for line in out.splitlines() if line.startswith("-")
        )
    return _ff_options


def _find_in_tools(stem):
    """First binary under <repo>/tools, at any depth in path order, whose
    name matches the glob `stem` spelled as this platform names an
    executable; None when there is none.

    The same rule as _exe_in: on Windows only a .exe counts, so a Linux
    build or a release archive sharing the name is passed over instead
    of found and then failed on at every file.
    """
    tools = _ROOT / "tools"
    if not tools.is_dir():
        return None
    for hit in sorted(tools.rglob(_exe_name(stem))):
        if hit.is_file():
            return hit
    return None


# PCI-SIG vendor IDs of the GPU makers FFVship ships a native build for,
# in the order they win when a machine holds both (an AMD iGPU beside an
# NVIDIA card runs CUDA on the card).
_GPU_VENDOR_IDS = (("10DE", "nvidia"), ("1002", "amd"))
_DISPLAY_CLASS_GUID = "{4d36e968-e325-11ce-bfc1-08002be10318}"


def _present_display_adapters():
    """Device instance IDs (PCI\\VEN_10DE&DEV_...\\...) of the display
    adapters present right now, asked of the PnP configuration manager
    with its present-only filter. Raises OSError when the query fails.

    The display class key in the registry cannot answer this: it keeps
    the driver entries of an adapter taken out of the machine but never
    uninstalled, so a swapped-out NVIDIA card would pick the CUDA build
    on an AMD machine and the SSIMULACRA2 column would fail every file.
    """
    import ctypes
    from ctypes import wintypes

    CR_SUCCESS, CR_BUFFER_SMALL = 0x00, 0x1A
    CM_GETIDLIST_FILTER_PRESENT, CM_GETIDLIST_FILTER_CLASS = 0x100, 0x200
    flags = CM_GETIDLIST_FILTER_CLASS | CM_GETIDLIST_FILTER_PRESENT
    cm = ctypes.WinDLL("cfgmgr32")
    size_fn = cm.CM_Get_Device_ID_List_SizeW
    size_fn.argtypes = [ctypes.POINTER(wintypes.ULONG), wintypes.LPCWSTR,
                        wintypes.ULONG]
    list_fn = cm.CM_Get_Device_ID_ListW
    list_fn.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.ULONG,
                        wintypes.ULONG]
    size_fn.restype = list_fn.restype = wintypes.ULONG
    # A second pass covers an adapter arriving between the two calls.
    for _ in range(2):
        n = wintypes.ULONG()
        cr = size_fn(ctypes.byref(n), _DISPLAY_CLASS_GUID, flags)
        if cr != CR_SUCCESS:
            break
        buf = ctypes.create_unicode_buffer(n.value)
        cr = list_fn(_DISPLAY_CLASS_GUID, buf, n.value, flags)
        if cr == CR_SUCCESS:
            return [s for s in buf[:n.value].split("\0") if s]
        if cr != CR_BUFFER_SMALL:
            break
    raise OSError(f"CM_Get_Device_ID_List failed (CONFIGRET {cr:#x})")


def _gpu_vendor():
    """Pick the FFVship build for this machine's GPU: 'nvidia', 'amd', or
    'Vulkan' (the universal build), matching the Vship release asset
    names FFVship_<vendor>.zip.

    Decided on the PCI vendor ID of each present display adapter, never
    on its name. Every other adapter, and a failed query, takes Vulkan,
    which runs on any Vulkan-capable GPU.
    """
    try:
        ids = [i.upper() for i in _present_display_adapters()]
    except (AttributeError, OSError):  # no cfgmgr32, or the query failed
        return "Vulkan"
    for vid, vendor in _GPU_VENDOR_IDS:
        if any(i.startswith(f"PCI\\VEN_{vid}&") for i in ids):
            return vendor
    return "Vulkan"


def _http_download(url, label, total=0):
    """GET url and return the body, rendering a progress bar while streaming.

    Same visual language as the encode bar. `total` is the expected size
    in bytes (falls back to the Content-Length header, then to a plain
    MB counter when neither is known). Off a terminal the bar is never
    redrawn, as with the encode bars: only the finished line is written.
    On failure a drawn bar is cleared, so the caller's reason starts on
    a clean line.
    """
    import urllib.request

    chunks, done, bar_w = [], 0, 20
    tty = sys.stdout.isatty()
    redraw = "\r" if tty else ""
    # Keep the whole line under ~80 cols: a console-wrapped line defeats
    # the \r overwrite and the bar prints as a wall of repeated lines.
    if len(label) > 24:
        label = label[:23] + "…"

    def render(final=False):
        if not (tty or final):
            return
        if total:
            filled = int(bar_w * done / total)
            body = (
                f"[{'█' * filled}{'░' * (bar_w - filled)}] "
                f"{done / total * 100:5.1f}%  "
                f"{done / (1 << 20):.1f}/{total / (1 << 20):.1f}MB"
            )
        else:
            body = f"{done / (1 << 20):.1f}MB"
        sys.stdout.write(
            f"{redraw}{stage_label('download')}{label} {body}"
        )
        sys.stdout.flush()

    # Render the 0% bar before opening the connection: the release hosts
    # can take 20s+ to answer, and a blank console reads as a hang.
    render()
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            total = total or int(r.headers.get("Content-Length") or 0)
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                chunks.append(chunk)
                done += len(chunk)
                render()
    except BaseException:
        if tty:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
        raise
    render(final=True)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return b"".join(chunks)


def _staging_path(dest, name):
    """Where a download of `name` into dest is written before it is
    trusted: a name the lookup never matches, carrying this process's id
    so two first runs launched together never write or delete each
    other's file. Ctrl-C cleans it up; a hard kill mid-download leaves it
    behind, and no sweep removes it (accepted)."""
    return dest / f"partial-{os.getpid()}-{name}"


def _fetch_pinned(url, label, sha256):
    """The body of a pinned release file; raises ValueError unless its
    SHA-256 is the pinned one."""
    data = _http_download(url, label)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("checksum mismatch, the file was refused")
    return data


def _zip_member(data, name):
    """The content of the one file named `name`, at any depth, in the
    zip archive `data`; raises ValueError unless there is exactly one."""
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = [
            m for m in z.infolist()
            if not m.is_dir() and Path(m.filename).name == name
        ]
        if len(members) != 1:
            raise ValueError(f"no single {name} in the archive")
        return z.read(members[0])


def _download_ffvship(dest):
    """First-run fetch of the pinned FFVship build for this machine's GPU
    into dest/ (FFVship.exe plus its DLLs, flat).

    Returns the exe path, or None on any failure with its reason printed:
    FFVship stays strictly optional, so a dead network or an odd GPU must
    never break the pipeline.
    """
    import io
    import zipfile

    if sys.platform != "win32":
        return None  # published zips are Windows binaries
    vendor = _gpu_vendor()
    name = f"FFVship {_FFVSHIP_VERSION} {vendor}"
    exe = dest / "FFVship.exe"
    staged = _staging_path(dest, exe.name)
    try:
        data = _fetch_pinned(
            _FFVSHIP_URL.format(version=_FFVSHIP_VERSION, vendor=vendor),
            name, _FFVSHIP_SHA256[vendor],
        )
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            # Flattened to base names: the release nests its files in one
            # folder, and a base name joined to dest cannot leave it.
            files = {
                Path(m.filename).name: m
                for m in z.infolist() if not m.is_dir()
            }
            if exe.name not in files:
                raise ValueError(f"no {exe.name} in the archive")
            dest.mkdir(parents=True, exist_ok=True)
            for n, m in files.items():
                if n != exe.name:
                    (dest / n).write_bytes(z.read(m))
            # The exe lands last and whole: an install cut short leaves
            # no FFVship.exe, so the next run downloads again instead of
            # finding a copy with DLLs missing.
            staged.write_bytes(z.read(files[exe.name]))
        staged.replace(exe)
        return exe
    except Exception as e:
        # The lookup found no exe and an install lands it last, so one
        # here now is the same pinned install finished by a run launched
        # beside this one. Windows refuses to overwrite a file that run
        # has open, which is the likely failure here; its copy serves.
        if exe.is_file():
            return exe
        print(f"{DIM}{name} download failed ({e}){RESET}")
        return None
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass


def find_ffvship_optional():
    """Locate FFVship under ./tools (any depth) or PATH; None if absent.

    On Windows, a miss triggers a one-time auto-download of the pinned
    build matching the detected GPU into tools/FFVship/. A failed
    download is not remembered, by choice, so every launch that finds no
    FFVship tries again and can wait out the download's 120 s timeout.
    """
    global _ffvship_exe
    if _ffvship_exe is False:
        on_path = shutil.which("FFVship")
        _ffvship_exe = (
            _find_in_tools("FFVship")
            or (Path(on_path) if on_path else None)
            or _download_ffvship(_ROOT / "tools" / "FFVship")
        )
    return _ffvship_exe


def _download_vmaf_cuda(dest):
    """First-run fetch of the pinned GPU scoring build into dest/, on a
    Windows machine with an NVIDIA card: libvmaf_cuda is CUDA only, and
    the pinned build is a Windows program.

    The release zip holds the program as ffmpeg.exe beside its licence
    texts. Only the program is kept, under the name the lookup asks
    for: named ffmpeg beside an ffprobe, it would be taken for the main
    build (_resolve_ff). Returns the exe path, or None with the reason
    printed: scoring falls back to the CPU, so a dead network or a
    deleted release must never break the pipeline.
    """
    if sys.platform != "win32" or _gpu_vendor() != "nvidia":
        return None
    name = f"ffmpeg-vmaf-cuda-{_VMAF_CUDA_VERSION}.exe"
    exe = dest / name
    staged = _staging_path(dest, name)
    try:
        data = _fetch_pinned(
            _VMAF_CUDA_URL.format(version=_VMAF_CUDA_VERSION),
            "GPU VMAF ffmpeg", _VMAF_CUDA_SHA256,
        )
        program = _zip_member(data, "ffmpeg.exe")
        dest.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(program)
        staged.replace(exe)
        return exe
    except Exception as e:
        # As in _download_ffvship: a run launched beside this one
        # installed the same build first and may be running it.
        if exe.is_file():
            return exe
        print(f"{DIM}GPU VMAF ffmpeg download failed ({e}){RESET}")
        return None
    finally:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass


def find_vmaf_cuda_optional():
    """An ffmpeg build that carries the libvmaf_cuda filter, for VMAF
    scoring only: the first `ffmpeg-vmaf-cuda*` program under ./tools
    (any depth), else the pinned build downloaded into
    tools/ffmpeg-vmaf-cuda/ on a Windows machine with an NVIDIA card;
    None when neither gives one.

    It goes by its own name and never as `ffmpeg`: a folder under tools/
    that holds ffmpeg and ffprobe is the build for everything
    (_resolve_ff), and this one must never encode. As with FFVship, a
    failed download is not remembered, so every launch without the
    build tries again.
    """
    global _vmaf_cuda_exe
    if _vmaf_cuda_exe is False:
        _vmaf_cuda_exe = (
            _find_in_tools("ffmpeg-vmaf-cuda*")
            or _download_vmaf_cuda(_ROOT / "tools" / "ffmpeg-vmaf-cuda")
        )
    return _vmaf_cuda_exe


def _download_encoder(dest):
    """First-run fetch of the pinned SVT-AV1-Essential build into dest/,
    trying this platform's builds in order.

    A release zip holds the encoder beside two companion tools, and
    only the encoder is kept. It is written under a name the lookup
    never matches and smoke-tested there, then renamed to carry its
    release's name (version visible, matched by the lookup's glob). So
    neither a download cut short nor a build this CPU cannot run is ever
    found by a later run. Returns the exe path, or None with each reason
    printed.
    """
    for build, sha256 in _ENCODER_BUILDS.get(sys.platform, ()):
        name = _exe_name(f"SvtAv1EncApp-{_ENCODER_VERSION}-Essential-{build}")
        exe = dest / name
        staged = _staging_path(dest, name)
        try:
            data = _fetch_pinned(
                _ENCODER_URL.format(version=_ENCODER_VERSION, build=build),
                f"SvtAv1EncApp v{_ENCODER_VERSION}", sha256,
            )
            program = _zip_member(data, _exe_name("SvtAv1EncApp"))
            dest.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(program)
            if sys.platform != "win32":
                os.chmod(staged, 0o755)
            # A build this CPU cannot run dies on an illegal instruction,
            # and the crash box would hold the run until clicked away.
            with suppress_win_error_dialog():
                probe = subprocess.run([str(staged), "--version"],
                                       capture_output=True, timeout=15)
            if probe.returncode == 0:
                staged.replace(exe)
                return exe
            print(f"{DIM}{name} can't run on this CPU{RESET}")
        except Exception as e:
            # As in _download_ffvship: a run launched beside this one
            # installed the same build first and may be running it.
            if exe.is_file():
                return exe
            print(f"{DIM}{name} failed ({e}){RESET}")
        finally:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass
    return None


def find_encoder():
    """The SvtAv1EncApp binary: under ./tools (any depth), else PATH,
    else the pinned build downloaded into tools/SVT-AV1-Essential/.
    Raises FileNotFoundError when all three come up empty.

    The glob keeps the lookup version-agnostic, so a binary dropped in
    by hand is found whatever version its filename carries.
    """
    on_path = shutil.which("SvtAv1EncApp")
    exe = (
        _find_in_tools("SvtAv1EncApp*")
        or (Path(on_path) if on_path else None)
        or _download_encoder(_ROOT / "tools" / "SVT-AV1-Essential")
    )
    if exe is None:
        raise FileNotFoundError(
            f"SvtAv1EncApp not found under {_ROOT / 'tools'} or PATH, and"
            f" none could be downloaded.\n  Download it from"
            f" {_ENCODER_RELEASE}"
        )
    return exe
