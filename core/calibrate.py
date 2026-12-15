"""Sample-to-full calibration: per-file measurements and the cross-file
cohort prior (rolling averages with shrinkage)."""

import json
import time

from .constants import (
    DEFAULT_BITRATE_DECAY, SCENE_OFFSET_PRIOR, VMAF_SLOPE_MAX, VMAF_SLOPE_MIN,
)
from .util import atomic_write_json, clamp


def _read_object(path):
    """A JSON file's object; {} when the file is missing, unreadable or
    holds anything but an object."""
    if not path.exists():
        return {}
    try:
        g = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return g if isinstance(g, dict) else {}


def load_global_calibration(root):
    """Load cross-file rolling averages used as defaults for new files,
    from an engine's calibration root (Engine.calibration_root). A
    missing, unreadable or malformed file is an empty cohort."""
    return _read_object(root / "_global_calibration.json")


def record_sample_pair(root, key, fields):
    """Add one file's sample→full pair to the engine's pair log, beside
    the cohort: `fields` join the entry under `key` (the file and its
    encode settings), replacing the values it already holds.

    The cohort keeps running averages only, and the per-file cache that
    holds a file's own reading goes when the cache is deleted, so this
    log is the one place a file's measured selection bias sits beside
    the offset and ratio its verify read and the aim the search took.
    It is the evidence the cold-start laws (scene_offset_center, the
    shrink target of ratio_prior) can be checked against. Nothing reads
    it at run time. A missing, unreadable or malformed log starts empty;
    an entry that is not an object is replaced."""
    path = root / "_sample_pairs.json"
    log = _read_object(path)
    prev = log.get(key)
    log[key] = {**(prev if isinstance(prev, dict) else {}), **fields}
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, log)


def file_calibration(cache, enc_tag):
    """This file's calibration block when it was measured under these
    encode settings (enc_tag), else None.

    Preset, film grain, tune, encoder flags and crop change every
    quantity in the block: the slope, the decay, and how the sample
    encodes against the full file. A block from other settings describes
    another encode, so no reader takes it as this one's, and the next
    write replaces it whole."""
    cal = cache.get("calibration")
    if isinstance(cal, dict) and cal.get("enc_tag") == enc_tag:
        return cal
    return None


# Pseudo-count for shrinking the cohort VMAF offset toward its structural
# center. The cohort average of n files is blended as if K additional
# center-valued files were observed, so a near-empty cohort can't fully
# steer new files: one outlier first file otherwise mispredicts every
# following file by its whole offset, costing an extra full encode each
# (the "cohort n=1" failure). Trust ramps with evidence: n=1 → 33%,
# n=10 → 83%, n=50 (N_CAP) → 96%.
COHORT_SHRINK_K = 2

# Cap on a cohort's count, so the rolling average keeps weighting new
# files at 1/N_CAP at least and stays responsive to drift (an encoder
# upgrade, a preset change) instead of freezing on its history.
N_CAP = 50

# Sanity range for a sample→full VMAF offset: a value outside it is a
# mis-measured probe, never a real selection bias, and is skipped.
OFFSET_MAX = 3.0


# Cohort key names per sampling mode. Scene-selected and evenly-spaced
# samples measure two different populations: the scene cohort's whole
# content is complexity-selection bias, which by construction does not
# exist in an evenly-spaced sample. Mixing them mis-aims both, so each
# mode keeps its own rolling average under its own keys. The scene keys
# keep their original names, so a cohort file written before the split
# stays valid and keeps steering scene-sampled files; the evenly-spaced
# keys are purely additive.
#
# Evenly-spaced files used to be excluded from the cohort outright —
# never rolled in, never read back — which pinned them to the fixed
# EVEN_SAMPLE_MARGIN guess forever. A real 34-minute file measured a
# true sample→full ratio of 1.04 against that guess's implied 0.95: the
# floor threshold came out 9% high, the search capped a quarter-step
# early, and the refine loop spent a second full encode recovering the
# headroom. Their own cohort is what retires that tax permanently.
_SCENE_KEYS = {
    "offset": ("vmaf_offset", "n_offset"),
    "ratio": ("ratio", "n_ratio"),
}
_EVEN_KEYS = {
    "offset": ("even_vmaf_offset", "n_even_offset"),
    "ratio": ("even_ratio", "n_even_ratio"),
}

# Mini-plan runs (a few 2s clips from a short source) are a third and
# fourth population. Their clips cover a large share of a short file, so
# their ratio sits near the file's own, while a standard plan's clips are
# a sliver of a long one: on one real batch the mini runs averaged ~1.00
# (even) and ~0.93 (scene), the long files ~0.96 and ~0.87. Steered by
# the mini-heavy average, two long files (one of each mode) landed ~4%
# under the floor and bought a second full encode of 34 and 63 minutes.
# The standard plan keeps the original keys; these are purely additive.
_MINI_SCENE_KEYS = {
    "offset": ("mini_vmaf_offset", "n_mini_offset"),
    "ratio": ("mini_ratio", "n_mini_ratio"),
}
_MINI_EVEN_KEYS = {
    "offset": ("mini_even_vmaf_offset", "n_mini_even_offset"),
    "ratio": ("mini_even_ratio", "n_mini_even_ratio"),
}


def cohort_keys(quantity, even, mini=False):
    """(value_key, count_key) in the cohort file for one quantity."""
    if mini:
        return (_MINI_EVEN_KEYS if even else _MINI_SCENE_KEYS)[quantity]
    return (_EVEN_KEYS if even else _SCENE_KEYS)[quantity]


def pair_sampled_as(per_file_cal, even, mini, sample):
    """True when the block's sample→full pair (its ratio and offset) was
    measured under this sampling mode and plan, on these clips (`sample`,
    sampling.sample_identity).

    The pair is the file's own reading of the population its cohort
    keys name, so it answers only a search that samples the same way: a
    scene pair read on a run that sampled evenly (a scene scan that
    failed once) charges that run the selection bias its sample does not
    carry. It is also a reading of one picture: after the picks change
    (--samples, the scene threshold, the selection rule) its offset
    belongs to clips no longer in the sample, and a real file's +1.30,
    read off clips that missed its one long shot, would have aimed the
    sample that holds that shot high. A block that never recorded its
    mode or its clips matches none."""
    return (
        isinstance(per_file_cal, dict)
        and per_file_cal.get("even") is bool(even)
        and per_file_cal.get("mini") is bool(mini)
        and isinstance(sample, str)
        and per_file_cal.get("sample") == sample
    )


def calibration_offset(per_file_cal, global_cal, prior_center=0.0, even=False,
                       mini=False, sample=None):
    """Pick the sample→full VMAF offset used to aim the sample search.

    Per-file calibration is a direct measurement of this exact file and is
    trusted as-is when its pair was sampled the same way, on the same
    clips (pair_sampled_as). The cohort average is indirect evidence
    (other files' offsets), so it's shrunk toward prior_center by
    n/(n+COHORT_SHRINK_K).

    prior_center is the structural expectation for the sampling mode:
    complexity-selected samples are the file's hardest scenes and read
    systematically LOW against the full encode (SCENE_OFFSET_PRIOR),
    while evenly-spaced samples are representative and center on 0.
    Shrinking scene-sampled cohorts toward 0 under-corrected every
    early file by most of its real offset — one wasted full re-encode
    each; with no cohort at all the center itself is the best estimate
    and is returned directly.

    `even` and `mini` are how this search sampled, and `sample` the clips
    it sampled (sampling.sample_identity; None for unknown, which no
    per-file pair answers). The mode and plan pick which cohort to read
    (see cohort_keys), and all three which per-file pair counts: the
    sampling modes and plans measure different populations and never
    share a value, and a pair of other clips measured another picture.

    Returns (offset, source_label); (None, None) when neither source has
    a usable value and the center is 0. Values outside ±OFFSET_MAX are
    treated as corrupt and skipped.
    """
    if pair_sampled_as(per_file_cal, even, mini, sample):
        o = per_file_cal.get("vmaf_offset")
        if isinstance(o, (int, float)) and -OFFSET_MAX <= o <= OFFSET_MAX:
            return float(o), "per-file"
    if isinstance(global_cal, dict):
        k_off, k_n = cohort_keys("offset", even, mini)
        g_off = global_cal.get(k_off)
        if isinstance(g_off, (int, float)) and -OFFSET_MAX <= g_off <= OFFSET_MAX:
            n = global_cal.get(k_n)
            if not isinstance(n, int) or n < 1:
                n = 1
            w = n / (n + COHORT_SHRINK_K)
            shrunk = g_off * w + prior_center * (1 - w)
            label = f"cohort n={n}"
            if abs(g_off - shrunk) >= 0.05:
                label += f", blended from {g_off:+.2f}"
            return shrunk, label
    if prior_center:
        return prior_center, "cold-start prior"
    return None, None


def scene_offset_center(bias, reference_bias):
    """Structural sample→full VMAF offset expected for THIS file.

    SCENE_OFFSET_PRIOR is the offset a fully complexity-biased sample
    reads — but how biased a given file's selection actually came out
    varies, and it is measurable up front (sampling.complexity_bias).
    A file whose hottest scenes barely clear its own average is
    effectively evenly sampled, and its offset is near 0; charging it the
    full structural prior aims the whole search low and buys a full
    re-encode. Scale linearly between the two: no bias, no offset;
    reference bias, the full prior.

    `reference_bias` is the cold-start belief about scene-selection bias
    (cfg["bitrate_margin"]) — the same number complexity_bias_margin uses
    as its upper bound, so both halves of the sample→full prediction are
    anchored to one scale rather than two that can drift apart.

    The law is linear because one field point anchors it (bias 1.03 read
    a true offset of +0.04) and the -0.75 end is assumed to sit at the
    reference bias; the clamp is what makes that assumption safe, since
    the result can only ever shrink the correction, never exceed it.
    That point was read off each scene's start window, not its clip as
    the bias is read now, so it is not on the current scale, and other
    readings on that old scale showed no link between bias and offset.
    Only files sampled under the span reading can test the law.
    Returns SCENE_OFFSET_PRIOR unchanged when the bias is unmeasurable.
    """
    if bias is None or not reference_bias or reference_bias <= 1.0:
        return SCENE_OFFSET_PRIOR
    return SCENE_OFFSET_PRIOR * clamp(
        (bias - 1.0) / (reference_bias - 1.0), 0.0, 1.0
    )


# Sanity range for a bitrate-decay slope d(log kbps)/d(quantizer). Real
# SVT-AV1 content measures ~0.04-0.2 per step; values outside are treated
# as corrupt and skipped.
DECAY_MIN, DECAY_MAX = 0.02, 0.5


def decay_prior(per_file_cal, global_cal, default=DEFAULT_BITRATE_DECAY):
    """Pick the starting bitrate-decay slope for the search's floor model,
    and for the refine loop after it, on every pass.

    Mirrors calibration_offset: a per-file measured decay is a direct
    measurement of this file and trusted as-is; the cohort average is
    blended toward `default` — the engine's own cold-start decay, what
    the search would otherwise assume — by n/(n+COHORT_SHRINK_K).

    `default` is per engine (Engine.default_decay) because the quantity
    is encoder physics: Essential's CRF curve is roughly half as steep as
    the generic ln2/6, so blending its cohort toward that generic value
    held every early file's estimate high and cost 1-2 extra probes each,
    for as long as the cohort stayed small.

    Returns (decay, source_label); (None, None) when neither source has a
    usable value (the search then uses `default` itself).
    """
    if isinstance(per_file_cal, dict):
        d = per_file_cal.get("decay")
        if isinstance(d, (int, float)) and DECAY_MIN <= d <= DECAY_MAX:
            return float(d), "per-file"
    if isinstance(global_cal, dict):
        g = global_cal.get("decay")
        if isinstance(g, (int, float)) and DECAY_MIN <= g <= DECAY_MAX:
            n = global_cal.get("n_decay")
            if not isinstance(n, int) or n < 1:
                n = 1
            w = n / (n + COHORT_SHRINK_K)
            shrunk = g * w + default * (1 - w)
            label = f"cohort n={n}"
            if abs(g - shrunk) >= 0.005:
                label += f", blended from {g:.3f}"
            return shrunk, label
    return None, None


def vmaf_slope_prior(per_file_cal):
    """The VMAF slope a search of this file last measured under these
    settings (per_file_cal from file_calibration), or None. The refine
    loop starts from it on every pass: a search stores its slope in the
    block when it ends, a resumed file runs no search, and a search can
    end without a slope.

    Per file only, never a cohort average: how fast VMAF falls per
    quantizer step is a property of this source's content.
    """
    if not isinstance(per_file_cal, dict):
        return None
    s = per_file_cal.get("vmaf_slope")
    if isinstance(s, (int, float)) and VMAF_SLOPE_MIN <= s <= VMAF_SLOPE_MAX:
        return float(s)
    return None


# Sample→full bitrate ratio range. Samples cut from the hottest scenes
# usually encode richer than the full file, so the ratio (full ÷ sample)
# is typically < 1 — but not always: when the bitrate is carried by
# something scene-independent (film grain everywhere, uniform detail),
# the sampled peaks barely exceed the file's average and the measured
# ratio runs slightly above 1 (1.13 observed on grain-heavy film). Those
# measurements are real signal for the floor model — clamping them to
# 1.0 silently over-caps the search — so the range admits them; 1.3
# still rejects nonsense from a mis-measured probe. Mirrors the gates in
# effective_sample_floor and the pipeline's calibration recorder.
RATIO_MIN, RATIO_MAX = 0.5, 1.3


def ratio_bias_scale(bias, reference_bias):
    """The factor a scene cohort's ratio is learned and read through:
    this file's selection bias (sampling.complexity_bias), bounded.

    A sample hotter than its file encodes richer than the file, and a
    cooler one leaner, so the sample→full ratio falls as the bias rises,
    about one for one: the law complexity_bias_margin already holds. A
    plain average of the ratio cannot see that. It aims a file whose
    sample is cooler than its average like one whose sample is hotter,
    and each lands on its own side of the bitrate band. On 14 real
    scene-sampled files, all held by the floor, bias ran from 0.90 to
    1.16 and ratio from 1.16 down to 0.90. Aimed by the plain average,
    the first full encode of seven left the band; in a replay of their
    logged pairs aimed through the bias, that of four.

    So the scene cohorts hold the ratio of a sample at bias 1.0: each
    file's ratio times this factor goes in (update_global_calibration),
    and the average divided by the next file's factor comes out
    (ratio_prior).

    Bounded to reference_bias on both sides, the most the cold start
    believes of the proxy (cfg["bitrate_margin"], the upper bound of
    complexity_bias_margin and the reference of scene_offset_center).
    1.0 when the bias is unmeasurable: the file is then learned and
    aimed as its ratio stands. The bias can come from the JSON cache (a
    resumed file's search record), so anything but a number counts as
    unmeasurable.
    """
    if (not isinstance(bias, (int, float)) or not reference_bias
            or reference_bias <= 1.0):
        return 1.0
    return clamp(bias, 1.0 / reference_bias, reference_bias)


def ratio_prior(per_file_cal, global_cal, margin, even=False, mini=False,
                sample=None, bias_scale=1.0):
    """Pick the sample→full bitrate ratio for the search's floor threshold,
    the one ratio effective_sample_floor divides the floor by.

    Mirrors calibration_offset: a per-file measured ratio is a direct
    measurement of this file and trusted as-is when its pair was sampled
    the same way, on the same clips (pair_sampled_as); the cohort
    average is shrunk toward the margin-implied ratio (1/margin — what
    effective_sample_floor would otherwise assume) by
    n/(n+COHORT_SHRINK_K).

    A scene cohort's average is the ratio at bias 1.0, so it is first
    divided by `bias_scale`, this file's own (ratio_bias_scale), and
    kept inside the ratio's sanity range. The even cohorts hold plain
    ratios and ignore it.

    This is the cross-file half of the sample→full bitrate calibration. The
    cohort already learns the ratio after every file
    (update_global_calibration); this is what finally feeds it back into the
    next file's floor search, instead of every fresh file re-paying the
    conservative-margin tax (the search over-predicting the video bitrate,
    capping the quantizer too low, and shipping a video well over the floor
    that the refine loop then has to climb back down with a second full
    encode).

    `even` picks which cohort to read (see cohort_keys) and, with it, the
    shrink target. For scene-selected samples that target is the
    margin-implied ratio — what effective_sample_floor would otherwise
    assume. Evenly-spaced samples are representative by construction, so
    their structural center is 1.0: EVEN_SAMPLE_MARGIN is a cold-start
    cushion against ratio noise, not a belief about the ratio, and
    shrinking toward it would hold every even-sampled file's threshold
    ~5% above the truth no matter how much evidence accumulated. `mini`
    picks the mini-plan cohort of the same mode; the centers are the same.
    Both also pick which per-file pair counts, with `sample`, the clips
    this search sampled (as in calibration_offset).

    Returns (ratio, source_label); (None, None) when neither source has a
    usable value (the search then falls back to the raw margin).
    """
    if pair_sampled_as(per_file_cal, even, mini, sample):
        r = per_file_cal.get("ratio")
        if isinstance(r, (int, float)) and RATIO_MIN <= r <= RATIO_MAX:
            return float(r), "per-file"
    if isinstance(global_cal, dict):
        k_rat, k_n = cohort_keys("ratio", even, mini)
        g = global_cal.get(k_rat)
        if isinstance(g, (int, float)) and RATIO_MIN <= g <= RATIO_MAX:
            n = global_cal.get(k_n)
            if not isinstance(n, int) or n < 1:
                n = 1
            label = f"cohort n={n}"
            if even:
                implied = 1.0
            else:
                implied = 1.0 / margin if margin and margin > 0 else 1.0
                g = clamp(g / bias_scale, RATIO_MIN, RATIO_MAX)
                if abs(bias_scale - 1.0) >= 0.005:
                    label += f" at bias {bias_scale:.2f}"
            w = n / (n + COHORT_SHRINK_K)
            shrunk = g * w + implied * (1 - w)
            if abs(g - shrunk) >= 0.005:
                label += f", blended from {g:.2f}"
            return shrunk, label
    return None, None


def update_global_calibration(root, vmaf_offset=None, ratio=None,
                              decay=None, even=False, mini=False,
                              bias_scale=1.0):
    """Roll new measurements into the engine's cohort calibration file.

    Per-file calibration only helps on re-runs of the same file. The
    cohort gives new files an informed starting point so first-
    encounter sample-vs-full mispredict is corrected up front, avoiding
    a wasted second full encode. n is capped at N_CAP.

    `even` and `mini` route the offset and ratio into that sampling
    mode's and plan's own keys (see cohort_keys). Decay is skipped by the
    split on purpose: it measures how this ENGINE's quantizer maps to
    bitrate, which is the same physics however the file was sampled, so
    both modes feed and read one shared average.

    A scene cohort takes `ratio` times `bias_scale`, the measured file's
    own (ratio_bias_scale): the ratio its sample would read at bias 1.0,
    kept inside the ratio's sanity range, where ratio_prior reads the
    average. The even cohorts take the ratio as measured.
    """
    g = load_global_calibration(root)
    if ratio is not None and not even:
        ratio = clamp(ratio * bias_scale, RATIO_MIN, RATIO_MAX)

    def roll(key, n_key, val):
        if val is None:
            return
        prev = g.get(key)
        n = g.get(n_key, 0)
        if not isinstance(prev, (int, float)) or not isinstance(n, int) or n <= 0:
            g[key] = float(val)
            g[n_key] = 1
            return
        n_new = min(n + 1, N_CAP)
        weight = 1.0 / n_new
        g[key] = prev * (1 - weight) + float(val) * weight
        g[n_key] = n_new

    roll(*cohort_keys("offset", even, mini), vmaf_offset)
    roll(*cohort_keys("ratio", even, mini), ratio)
    roll("decay", "n_decay", decay)
    g["t"] = time.time()

    root.mkdir(parents=True, exist_ok=True)
    path = root / "_global_calibration.json"
    atomic_write_json(path, g)
