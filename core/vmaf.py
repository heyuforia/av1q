"""VMAF measurement via ffmpeg's libvmaf filter with the VMAF v1
models, plus the shared file-cached wrapper both pipelines build on."""

import json
import math
import subprocess
import time

from .color import to_format, yuv_filter
from .constants import VMAF_HFR_MIN_FPS
from .fit import fit_filter, fit_input
from .probe import (
    UNTAGGED, detect_hwaccel, get_fps, hw_decode_unsafe, parse_rate, res_tier,
)
from .sharpen import sharpen_filter
from .tools import ffmpeg_exe, ffprobe_exe
from .ui import RED, RESET
from .util import (
    _temp_files, atomic_write_json, escape_filter_path, make_temp_log, run_cmd,
)

# The model family every score is read on. The targets, the acceptance
# band and each file's calibration are numbers on this family's scale,
# and a score of another family is another ruler: Netflix calibrated v1
# to v0.6.1 on average only, and one fast-moving clip read 4 points
# lower on v1 while a calm file read level.
_MODEL_FAMILY = "vmaf_v1.0.16"


def vmaf_model(meta):
    """The built-in libvmaf model that scores this file's pictures.

    Two facts of the file pick it. The resolution tier picks the screen
    the model assumes: the 4K model (4K at 1.5 screen heights, 0 to 100,
    the one Netflix names as the 4K default) from the 2160 tier up, the
    1080p model at 3 screen heights below it. A 3840x1600 film fills a
    4K screen's width, and a portrait 1440x2560 clip is a 1440p picture
    turned on its side. The frame rate picks the motion reading: from
    VMAF_HFR_MIN_FPS up, the model Netflix calibrated for 50 and 60 fps.

    The rate is the file's mean one, frames shown per second, which is
    the gap the motion feature sees between neighbour frames: the exact
    mean when the container states its frame count, else the stated
    average, else ffmpeg's own guess. Read from the file's facts only,
    never from the pair measured, so a sample probe and the full encode
    of one file are scored by one model.
    """
    rate = (
        meta.get("mean_fps")
        or parse_rate(meta.get("fps"))
        or parse_rate(meta.get("picture_rate"))
        or 0.0
    )
    hfr = "_hfr" if rate >= VMAF_HFR_MIN_FPS else ""
    screen = (
        "_1d5h_2160" if res_tier(meta["w"], meta["h"]) >= 2160 else "_3d0h"
    )
    return f"{_MODEL_FAMILY}{hfr}{screen}"


def model_load_error():
    """None when the resolved ffmpeg build scores with the v1 models,
    else one line saying why not.

    Asked by a real measurement of two generated pictures, as
    detect_hwaccel asks its decoder: the build's filter list names
    libvmaf the same whatever models its libvmaf carries, and a libvmaf
    from before 3.2.0 has none of this family. One model answers for
    all: libvmaf got the whole family in one release. The pictures are
    640 wide because the family's banding feature refuses a picture
    under 216 pixels on both sides.
    """
    picture = ["-f", "lavfi", "-i", "color=s=640x360:d=0.2"]
    try:
        # -nostdin: a 'c' typed in the window would hold the run to the
        # timeout, which would read as a build without the models.
        r = subprocess.run(
            [ffmpeg_exe(), "-v", "error", "-hide_banner", "-nostdin",
             *picture, *picture,
             "-filter_complex",
             "[0:v]format=yuv420p[r];[1:v]format=yuv420p[d];"
             f"[d][r]libvmaf=model=version={_MODEL_FAMILY}_3d0h",
             "-f", "null", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", timeout=60,
        )
    except subprocess.TimeoutExpired:
        return "the test measurement timed out"
    except OSError as e:
        return str(e)
    if r.returncode == 0:
        return None
    # The first line: ffmpeg names the cause there, and its last lines
    # say only that the run failed.
    return ((r.stderr or "").strip().splitlines() or [""])[0] or (
        f"exit {r.returncode}")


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

    meta["vmaf_pair"] says which reference frame each encoded frame is
    scored against. vmaf_cached sets it: "index" for every sample
    measurement, the engine's own mode (Engine.vmaf_full_pair) for a
    full one.

    "index" pairs frames by INDEX instead of by timestamp: both chains
    get identical synthetic timestamps so framesync matches frame n
    with frame n. The sample pair is frame-aligned by construction (the
    search source feeds the encoder 1:1), while its container
    timestamps inherit quirks from stream-copied cuts of irregular
    sources — which the timestamp/fps chain turned into one-sided
    dup/drops, collapsing sample VMAF (flat ~76 / P5 ~2 on a sound
    encode, even in software decode).

    A full pair is matched by timestamp, in one of two ways.

    "grid" (and a meta that states no mode), for an encode made from a
    constant-rate feed of the source: the feed's conversion changes
    the frame count, so both chains are re-timed onto one grid at the
    encode's rate, and mirroring that conversion on the reference is
    exactly what keeps full VMAF aligned.

    "time", for an encode that holds each source frame at its own time:
    both chains keep their frames, and each encoded frame is scored
    once, against the reference frame NEAREST in time. Nearest, because
    the encode's container rounds a time to its tick (1 ms in
    Matroska) and the reference keeps the exact one: the default
    match, the last frame at or before, took the frame before for
    every time that was rounded down (mean 84 for 92 on one clip). No
    grid, because on a source with variable timing a grid at the
    stream's mean rate never shows the frames that come faster (one in
    four of a phone screen recording), shows the slow ones more than
    once, and a frame whose time sits on a slot's edge falls into
    another slot on each side.

    Both pictures reach the model as 8-bit 4:2:0. The v1 models read
    color as well as brightness, so the reference must be prepared by
    the encoder feed's own steps in all three planes: an RGB reference
    is converted as the feed converts it (color.yuv_filter), and the
    8-bit step keeps the range of a full-range picture on both sides
    (color.to_format).
    """
    index_pair = meta.get("vmaf_pair") == "index"
    time_pair = meta.get("vmaf_pair") == "time"
    fps = None if index_pair or time_pair else get_fps(dist)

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
        if is_ref and yuv_filter(meta):
            f.append(yuv_filter(meta))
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
            # The tonemap made limited range, whatever came in.
            f.append("format=yuv420p")
        else:
            f.append(to_format(meta, "yuv420p"))
        return ",".join(f)

    pf_ref = build_chain(is_ref=True)
    pf_dist = build_chain(is_ref=False)
    log = make_temp_log(cache_dir, "vmaf", "json")

    th = f":n_threads={threads}" if threads > 1 else ""
    sync = ":ts_sync_mode=nearest" if time_pair else ""
    # The scored frames leave the graph at the encode's own times.
    # ffmpeg's null output would round them onto ticks of one frame at
    # its guessed rate, and print an error line for each frame that
    # then shares a tick, thousands on a source with variable timing,
    # ahead of the one line that names a real failure.
    out_tb = ["-enc_time_base", "filter"] if time_pair else []
    model = vmaf_model(meta)

    try:
        hw = detect_hwaccel()
        # Probed from each file, never read from meta: on the sample path
        # ref is the search source (essential's is the x264 clean sample),
        # not the file meta describes.
        if hw and (_sw_decode_only(ref) or _sw_decode_only(dist)):
            hw = None
        for accel in ([hw, None] if hw else [None]):
            # -nostdin: the log is read as the whole measurement on exit
            # 0, and ffmpeg's interactive 'q' would end the run there
            # with a log of the first frames only.
            cmd = [ffmpeg_exe(), "-v", "error", "-hide_banner", "-nostdin"]
            if accel:
                cmd += ["-hwaccel", accel]
            cmd += [*fit_input(meta), "-i", str(ref)]
            if accel:
                cmd += ["-hwaccel", accel]
            cmd += ["-i", str(dist)]
            cmd += [
                "-filter_complex",
                f"[0:v]{pf_ref}[r];[1:v]{pf_dist}[d];"
                f"[d][r]libvmaf=model=version={model}:"
                f"n_subsample={subsample}{th}{sync}:"
                f"log_fmt=json:log_path={escape_filter_path(log)}",
                *out_tb,
                # The graph's unlabeled output stops only the automatic
                # video pick: without -an ffmpeg also maps and decodes the
                # best audio track, and one it cannot decode fails the run.
                "-an", "-f", "null", "-",
            ]
            r = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
            if r.returncode == 0:
                break
        else:
            tail = "\n".join((r.stderr or "").splitlines()[-80:])
            raise RuntimeError(f"VMAF ffmpeg failed (exit {r.returncode})\n{tail}")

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
                threads, log_dir, key_base, q_key, full_pair=None,
                measure=None):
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
    timestamp pairing, in the way `full_pair` names, the engine's
    Engine.vmaf_full_pair.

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
    elif full_pair:
        meta = {**meta, "vmaf_pair": full_pair}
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
