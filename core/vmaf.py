"""VMAF measurement via ffmpeg's libvmaf filter, on the GPU through
libvmaf_cuda when a scoring build and an NVIDIA card are there, plus the
shared file-cached wrapper both pipelines build on."""

import json
import math
import subprocess
import time

from .fit import fit_filter, fit_input
from .probe import (
    UNTAGGED, detect_hwaccel, get_fps, hw_decode_unsafe, res_tier,
)
from .sharpen import sharpen_filter
from .tools import (
    ffmpeg_exe, ffprobe_exe, find_vmaf_cuda_optional,
    missing_ffmpeg_components,
)
from .ui import DIM, RED, RESET
from .util import (
    _temp_files, atomic_write_json, escape_filter_path, make_temp_log, run_cmd,
    suppress_win_error_dialog,
)

_cuda_probe = None  # memo: (scoring command or None, filters it lacks)

# One named CUDA device for both uploads. libvmaf_cuda copies its two
# inputs inside the CUDA context of the first and checks nothing about
# the second. hwupload takes the device named here; hwupload_cuda opens
# a context of its own per instance and would hand the filter frames
# from two.
_CUDA_DEVICE = ["-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu"]

# Every filter a GPU measurement can name: the fit, the frame pairing,
# the crop, the sharpening, the HDR tonemap, the upload and the scoring,
# and `color`, the picture the scoring probe generates. The pinned
# scoring build is made with these filters and few others, so a name
# added here needs a new build that carries it before the pin serves
# it.
_CUDA_FILTERS = (
    "scale", "pad", "format", "settb", "setpts", "fps", "crop", "cas",
    "setparams", "zscale", "tonemap", "hwupload", "libvmaf_cuda", "color",
)


def _probe_cuda():
    """(the scoring build's command when it can score on this machine's
    card, else None; the names of _CUDA_FILTERS the build lacks). Asked
    once, of the build find_vmaf_cuda_optional gives; no build is
    (None, ()).

    Two questions, both asked of the build itself. First its filter
    list: the run below names three filters, so a build without another
    one a real chain holds would pass it and then fail every
    measurement. Then a real run, as detect_hwaccel asks its decoder:
    two generated pictures uploaded and scored. The filter list cannot
    answer that one, because it names libvmaf_cuda just the same on a
    machine with no NVIDIA card or with a driver the build cannot use.
    """
    global _cuda_probe
    if _cuda_probe is None:
        _cuda_probe = (None, ())
        exe = find_vmaf_cuda_optional()
        if exe:
            picture = ["-f", "lavfi", "-i", "color=s=640x360:d=0.2"]
            try:
                # A build that cannot start must read as unusable, never
                # hold the launch on a Windows crash box.
                with suppress_win_error_dialog():
                    lacks = missing_ffmpeg_components(
                        filters=_CUDA_FILTERS, exe=str(exe))
                    if lacks:
                        _cuda_probe = (None, tuple(lacks))
                        return _cuda_probe
                    # -nostdin: a 'q' typed in the window would end the
                    # run at exit 0 with nothing scored, and a 'c' would
                    # hold it to the timeout.
                    r = subprocess.run(
                        [str(exe), *_CUDA_DEVICE, "-v", "error",
                         "-hide_banner", "-nostdin", *picture, *picture,
                         "-filter_complex",
                         "[0:v]format=yuv420p,hwupload[r];"
                         "[1:v]format=yuv420p,hwupload[d];"
                         "[d][r]libvmaf_cuda",
                         "-f", "null", "-"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        timeout=60,
                    )
                if r.returncode == 0:
                    _cuda_probe = (str(exe), ())
            except (subprocess.TimeoutExpired, OSError, RuntimeError):
                pass
    return _cuda_probe


def cuda_scorer():
    """The scoring build's command when it can score on this machine's
    card, else None (_probe_cuda)."""
    return _probe_cuda()[0]


def cuda_missing_filters():
    """The filters a GPU measurement can name that the scoring build
    was built without. Empty when it has them all, and when there is
    no build (_probe_cuda)."""
    return _probe_cuda()[1]


def _sw_decode_only(path):
    """True when this stream's profile is on the hw-unsafe list (see
    probe.HW_UNSAFE_PROFILES): x264's lossless clean-sample reference
    collapsed sample VMAF to ~71 through a Blackwell decode that
    claimed the profile, while software decode is bit-exact. An
    unreadable profile is False, like an unknown one."""
    try:
        r = run_cmd([
            ffprobe_exe(), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=profile",
            "-of", "default=nw=1:nk=1", str(path),
        ])
    except RuntimeError:
        return False
    return hw_decode_unsafe((r.stdout or "").strip())


def measure_vmaf(ref, dist, meta, subsample, threads, cache_dir):
    """Compute VMAF score between reference and distorted video.

    meta["vmaf_pair"] == "index" pairs frames by INDEX instead of by
    timestamp: both chains get identical synthetic timestamps so
    framesync matches frame n with frame n. vmaf_cached sets this for
    every sample measurement: the pair is frame-aligned by construction
    (the search source feeds the encoder 1:1), while its container
    timestamps inherit quirks from stream-copied cuts of irregular
    sources — which the timestamp/fps chain turned into one-sided
    dup/drops, collapsing sample VMAF (flat ~76 / P5 ~2 on a sound
    encode, even in software decode). The full path must keep timestamp
    pairing: there the encode-side CFR conversion changes the frame
    count, and mirroring that conversion on the reference is exactly
    what keeps full VMAF aligned.

    With a scoring build (cuda_scorer) the score is computed on the
    card: that build runs the whole command, both pictures are prepared
    on the CPU exactly as below and then uploaded, and libvmaf_cuda
    scores them. Only the arithmetic moves: on a real sample the mean
    and P5 matched the CPU's to four decimals and no frame differed by
    0.01. A failed GPU attempt is measured again by the main build on
    the CPU, and a line says so.
    """
    index_pair = meta.get("vmaf_pair") == "index"
    fps = None if index_pair else get_fps(dist)

    def build_chain(is_ref):
        # The fit, crop and sharpening apply only to the ref chain: dist
        # was encoded from the fitted, cropped, sharpened picture.
        # Cropping it again here would shave off real picture content and
        # silently tank VMAF.
        #
        # The fit first, as in the encoder's feed. A rebuilt graph is a
        # new libvmaf that writes its log over the old one's, so the
        # score would cover only the frames after the last size change.
        f = [fit_filter(meta)] if is_ref and fit_filter(meta) else []
        if index_pair:
            # Identical re-stamp on both chains -> framesync pairs 1:1
            # by index. The rate constant is arbitrary (VMAF scores
            # per frame; nothing is temporally resampled).
            f += ["settb=AVTB", "setpts=N/(25*TB)"]
        else:
            f.append("setpts=PTS-STARTPTS")  # normalize MP4 edit lists
            if fps:
                f.append(f"fps={fps}")
        if is_ref and meta.get("crop"):
            f.append(f"crop={meta['crop']}")
        # Before the tonemap: the encoder sharpened the source's own
        # signal (PQ on HDR), so the reference must be sharpened there too.
        if is_ref and sharpen_filter(meta):
            f.append(sharpen_filter(meta))
        if meta["hdr"]:
            # Gate on HDR signaling, not bit depth: SDR 10-bit needs no
            # tonemap, and untagged SDR (common in screen-recording ProRes)
            # would make zscale fail with "no path between colorspaces".
            #
            # zscale must know the input transfer/primaries/matrix to
            # linearize, so fill in only the tags the stream is missing
            # with HDR defaults before the conversion.
            tags = []
            if meta["ct"] in UNTAGGED:
                tags.append("color_trc=smpte2084")
            if meta["cp"] in UNTAGGED:
                tags.append("color_primaries=bt2020")
            if meta["cs"] in UNTAGGED:
                tags.append("colorspace=bt2020nc")
            if tags:
                f.append("setparams=" + ":".join(tags))
            # tonemap expects linear-light RGB input: linearize first
            # (float RGB), convert primaries in linear space, tonemap, then
            # convert transfer/matrix/range back to SDR bt709.
            f += [
                "zscale=t=linear:npl=100",
                "format=gbrpf32le",
                "zscale=p=bt709",
                "tonemap=hable:desat=0",
                "zscale=t=bt709:m=bt709:r=tv",
            ]
        f.append("format=yuv420p")
        return ",".join(f)

    pf_ref = build_chain(is_ref=True)
    pf_dist = build_chain(is_ref=False)
    log = make_temp_log(cache_dir, "vmaf", "json")

    th = f":n_threads={threads}" if threads > 1 else ""
    # The 4K model assumes a 4K screen, so it follows the resolution
    # tier: a 3840x1600 film fills a 4K screen's width, and a portrait
    # 1440x2560 clip is a 1440p picture turned on its side.
    model = (
        "vmaf_4k_v0.6.1" if res_tier(meta["w"], meta["h"]) >= 2160
        else "vmaf_v0.6.1"
    )

    try:
        hw = detect_hwaccel()
        # Probed from each file, never read from meta: on the sample path
        # ref is the search source (essential's is the x264 clean sample),
        # not the file meta describes.
        if hw and (_sw_decode_only(ref) or _sw_decode_only(dist)):
            hw = None
        scorer = cuda_scorer()
        # (scoring build or None, hardware decoder or None) in the order
        # tried: GPU scoring first, each with the hardware decoder first.
        attempts = [
            (gpu, accel)
            for gpu in ([scorer, None] if scorer else [None])
            for accel in ([hw, None] if hw else [None])
        ]

        gpu_error = None
        for gpu, accel in attempts:
            cmd = [gpu, *_CUDA_DEVICE] if gpu else [ffmpeg_exe()]
            # -nostdin: the log is read as the whole measurement on exit
            # 0, and ffmpeg's interactive 'q' would end the run there
            # with a log of the first frames only.
            cmd += ["-v", "error", "-hide_banner", "-nostdin"]
            if accel:
                cmd += ["-hwaccel", accel]
            cmd += [*fit_input(meta), "-i", str(ref)]
            if accel:
                cmd += ["-hwaccel", accel]
            cmd += ["-i", str(dist)]
            # libvmaf_cuda takes libvmaf's options, n_threads excepted:
            # with it the filter dies on an access violation.
            upload, scoring = (
                (",hwupload", "libvmaf_cuda=") if gpu else ("", "libvmaf=")
            )
            cmd += [
                "-filter_complex",
                f"[0:v]{pf_ref}{upload}[r];[1:v]{pf_dist}{upload}[d];"
                f"[d][r]{scoring}model=version={model}:"
                f"n_subsample={subsample}{'' if gpu else th}:"
                f"log_fmt=json:log_path={escape_filter_path(log)}",
                # The graph's unlabeled output stops only the automatic
                # video pick: without -an ffmpeg also maps and decodes the
                # best audio track, and one it cannot decode fails the run.
                "-an", "-f", "null", "-",
            ]
            # A GPU attempt that crashes must fall through to the next
            # one, never stop the batch on a Windows crash box.
            with suppress_win_error_dialog():
                r = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace",
                )
            if r.returncode == 0:
                break
            if gpu:
                # The first line: ffmpeg names the cause there, and its
                # last lines say only that the run failed.
                gpu_error = (
                    (r.stderr or "").strip().splitlines() or [""]
                )[0] or f"exit {r.returncode}"
        else:
            tail = "\n".join((r.stderr or "").splitlines()[-80:])
            raise RuntimeError(f"VMAF ffmpeg failed (exit {r.returncode})\n{tail}")
        if gpu_error and not gpu:
            print(f" {DIM}VMAF scored on the CPU, GPU scoring failed"
                  f" ({gpu_error}){RESET}")

        with open(log, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        mean = data.get("pooled_metrics", {}).get("vmaf", {}).get("mean")
        scores = sorted(
            fr.get("metrics", {}).get("vmaf", 0)
            for fr in data.get("frames", [])
            if fr.get("metrics", {}).get("vmaf") is not None
        )
        p5 = scores[max(0, int(len(scores) * 5 / 100) - 1)] if scores else mean

        if log.exists():
            log.unlink()
        _temp_files.discard(log)
        return {
            "mean": float(mean) if mean is not None else float("nan"),
            "p5": float(p5) if p5 is not None else float("nan"),
        }

    except (RuntimeError, OSError, ValueError) as e:
        # OSError and ValueError: an exit-0 run whose log is missing or
        # torn is the same failure, not a reason to fail the whole file.
        print(f" {RED}VMAF error: {e}{RESET}")
        try:
            if log.exists():
                log.unlink()
        except OSError:
            pass
        _temp_files.discard(log)
        return {"mean": float("nan"), "p5": float("nan")}


def stored_vmaf(entry, key, size):
    """The score cached under `key` ({'mean','p5'}) when it measured an
    encode of this size, else None.

    The sample and the full encode at one quantizer share an entry, so
    each score records its own encode's size: one shared size, rewritten
    by whichever was measured last, would send the other through a fresh
    measurement, a whole-file VMAF when a new search lands on a verified
    quantizer. An entry without per-score sizes holds one shared `size`,
    which vouches only for the score measured last.
    """
    if not isinstance(entry, dict) or key not in entry:
        return None
    if entry.get(f"{key}_size", entry.get("size")) != size:
        return None
    return {
        "mean": float(entry[key]),
        "p5": float(entry.get(f"{key}_p5", entry[key])),
    }


def vmaf_cached(ref, dist, meta, q, cache, cache_path, *, tag=None,
                threads, log_dir, key_base, q_key, measure=None):
    """Compute VMAF with file-based caching — shared by both pipelines'
    exact-signature wrappers.

    The two cache layouts deliberately differ and are FROZEN:
      av1q       entries[str(cq)]     value keys 'full' / 'sample_full'
      essential  entries[crf_str(q)]  value keys 'vmaf' / 'sample_vmaf'
    Each value key carries '<key>_p5' and '<key>_size' beside it (see
    stored_vmaf).
    Key separation is what keeps essential's SSIMU2-era entries from ever
    being misread as VMAF — the sig never changes by policy, so these key
    names and `q_key` formats must never change either.

    A tagged measurement is a sample probe, and sample pairs are matched
    by frame index (see measure_vmaf); untagged full-file pairs keep
    timestamp pairing.

    `measure` defaults to this module's measure_vmaf; the wrappers inject
    a late-binding closure so their module-level monkeypatch seam stays
    intact for the tests.
    """
    if not dist.exists() or not ref.exists():
        return {"mean": float("nan"), "p5": float("nan")}
    try:
        dist_size = dist.stat().st_size
    except OSError:
        return {"mean": float("nan"), "p5": float("nan")}

    if measure is None:
        measure = measure_vmaf
    if tag:
        meta = {**meta, "vmaf_pair": "index"}
    key = f"{tag}_{key_base}" if tag else key_base
    hit = stored_vmaf(cache["entries"].get(q_key), key, dist_size)
    if hit:
        return hit

    result = measure(ref, dist, meta, 1, threads, log_dir)

    if math.isfinite(result["mean"]) and 0 <= result["mean"] <= 100:
        cache["entries"].setdefault(q_key, {}).update({
            key: result["mean"], f"{key}_p5": result["p5"],
            f"{key}_size": dist_size,
            "t": time.time(),
        })
        atomic_write_json(cache_path, cache)

    return result
