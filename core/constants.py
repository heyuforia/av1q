"""Shared domain constants and encode policy: container whitelist, the
run-wide numbers both launchers seed into cfg, per-resolution VMAF
targets and bitrate floors, and the search/refine economics."""

import math

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".mov", ".m4v", ".ts", ".avi", ".webm"}
INTRA_ONLY_CODECS = {"prores", "dnxhd", "mjpeg", "rawvideo", "ffv1", "jpeg2000", "cfhd"}

# Run-wide policy the launchers seed into cfg. One source for both
# pipelines: everything that shapes a search must stay in sync between
# the two scripts, and a literal repeated in each is how they drift.

# Output container. Matroska carries whatever audio and subtitle streams
# the source has (the mux ladder steps the few it rejects down to SRT).
OUTPUT_CONTAINER = ".mkv"

# VMAF noise epsilon: two scores closer than this are the same score. It
# is the acceptance band's lower edge (target - tol), the hysteresis above
# the band top wherever a full encode is judged (the refine loop and the
# full-file search), and the pass/fail color's threshold — nothing
# anywhere acts on a difference smaller than this.
VMAF_TOLERANCE = 0.1

# Cold-start sample→full bitrate margin for complexity-selected samples:
# the hardest scenes are modeled as encoding ~20% hotter than the whole
# file, so a sample must clear margin × floor for the video to clear the
# floor. Superseded per file by the measured complexity spread (bounded
# to only ever tighten it) and by the cohort ratio once one exists;
# evenly-spaced samples use EVEN_SAMPLE_MARGIN instead (below).
BITRATE_MARGIN = 1.20

# Sample clip length: the stretch of each scene a clip is meant to hold.
# 6s spans several GOPs at any common keyint, enough for one probe's VMAF
# to average over real coding decisions; variety comes from sampling more
# scenes (SAMPLE_SCALE_*), never longer ones. A clip that must start on
# the keyframe before its scene runs longer by that lead-in.
SAMPLE_DURATION = 6.0

# Scenes shorter than this are never sampled: a clip holds min(scene,
# SAMPLE_DURATION), and under 2s it is too few frames for a VMAF mean to
# say anything about the scene. For the same reason a clip starts on a
# keyframe inside its scene only when this much of the stretch is left.
MIN_SCENE_DURATION = 2.0

# Sources under this are too short to sample by scenes: the sampling
# plan drops to the mini plan or full-file search (its own amortization
# gate, SAMPLE_MIN_RATIO, is higher at the default --samples), and the
# crop scan uses evenly spaced windows instead of scene picks.
SHORT_THRESHOLD = 48

# Amortization gate of the configured sampling plan: the source must run
# longer than this many times what its clips cut, or each probe encodes
# nearly the whole file and the final full encode and verify come on top.
# Below it the plan steps down to the mini plan (MINI_SAMPLE_*). Counted
# on the clips as cut, lead-ins included: a clip starts on the keyframe
# before its scene, so sparse keyframes can stretch it far past its 6s.
SAMPLE_MIN_RATIO = 1.25

# scdet cut threshold, well under the filter's stock 10: soft cuts and
# dissolves register too. A missed cut means a complex scene never
# reaches the candidate list; a false cut only splits one scene in two.
SCENE_THRESHOLD = 3

# Packet-stat complexity is measured per window of this many seconds:
# fine enough to tell one scene from the next, coarse enough that a
# window's mean packet size averages over a whole GOP's worth of frames
# instead of reading one keyframe. Scenes and sample clips are read over
# the windows they span, each weighted by its seconds inside the span
# (analyze.span_complexity), so every consumer buckets time the same way.
COMPLEXITY_WINDOW = 5.0

# Wall-clock budget for one whole-file pass (the scdet decode, a packet
# demux, essential's VFR pts scan): 1× the source's runtime, floored so
# short files get a real allowance and ceiled so a genuinely hung
# process can't block a batch forever. Decode at 640px runs many times
# realtime and a demux at I/O speed, so the budget only trips on a
# stall; a fixed short cap used to kill the scan on exactly the long
# films that most need complexity-biased selection.
SCAN_TIMEOUT_MIN = 300
SCAN_TIMEOUT_MAX = 3600

# Resolution tiers (res_tier in core/probe.py) are the 16:9 screens a
# picture fills in width or height. A picture within this fraction of a
# screen's width or height still fills it: rips trim a few pixels off
# the edges (1916x800, 3832x1600), and an exact rule would drop such a
# film a whole tier, to a lower floor, and a 4K film to the HD target
# and VMAF model. The tiers sit at least 1.33x apart, so the allowance
# never lifts a picture into the tier above its own.
TIER_ALLOWANCE = 0.05

# Automatic VMAF target per resolution tier, used when --vmaf is not
# given. A tier without its own entry takes the next lower one (1080p
# and 1440p read 720's, 4320p reads 2160's). Every tier sits in the 93
# to 95 band where an encode reads as indistinguishable from its source
# on average. A file finished under an older value keeps its encode:
# the skip check runs before the probe, so it cannot know the automatic
# target. --overwrite searches it again at the new value.
TARGET_VMAF_BY_RES = {0: 93.0, 720: 94.0, 2160: 93.0}

# Mean frame rate from which a file is scored by the VMAF v1 model made
# for high frame rates. Netflix calibrated the standard models for 24 to
# 30 fps and the high frame rate ones for 50 and 60 fps, about double.
# The cut sits between the two groups, so 48 fps, double the cinema
# rate, is on the high side.
VMAF_HFR_MIN_FPS = 40.0

# av1q's peak cap: libsvtav1 runs capped CRF with a max bitrate of
# MAXRATE_FACTOR × the source's own bitrate (the container's rate, audio
# included). A ceiling on peaks, never a target: SVT checks it over each
# 60-frame window and allows 50% over it, so a stretch may reach ~2.4×
# the source's average. When the container states no bitrate,
# FALLBACK_MAXRATE's per-tier value stands in for the source's rate and
# is multiplied the same way. av1q-essential encodes uncapped. The
# container's rate stays the base: a picture-only rate would need a
# packet read of every source, and would change av1q's encodes at equal
# CQ with nothing in the encode signature to notice.
MAXRATE_FACTOR = 1.6

FALLBACK_MAXRATE = {
    0: 8_000_000, 720: 12_000_000, 1080: 25_000_000,
    1440: 35_000_000, 2160: 45_000_000, 4320: 60_000_000,
}

# Default --sharpen strength (cas, 0-1) in both pipelines, chosen by eye
# on an A/B. The crisper look costs bitrate wherever VMAF sets the size
# (about 48% on a 4K HDR clip at equal VMAF) and nothing where the floor
# does. --sharpen 0 encodes the unsharpened picture.
SHARPEN_STRENGTH = 0.5

# Starvation backstops, not targets.
MIN_BITRATE_KBPS = {0: 0, 720: 1000, 1080: 1800, 1440: 2500, 2160: 4500, 4320: 8000}

# Bitrate acceptance band: a video anywhere in [floor, floor × BITRATE_BAND]
# has hit the floor closely enough. The refine loop and the full-file
# search accept the whole band, so neither spends an extra full encode
# shaving the last few percent off a video that's already there (e.g.
# trimming 5330kbps toward 5000 when the floor is 5000), and their bitrate
# jumps aim at the band's center, as does the sample search when its
# sample→full ratio carries no cushion. 1.1 keeps the overshoot under ~one
# CQ grid step.
BITRATE_BAND = 1.1

# Sample→full bitrate margin for evenly-spaced sampling. The normal margin
# (BITRATE_MARGIN, carried as cfg["bitrate_margin"]) models complexity-
# selection bias: samples cut from the hardest scenes encode hotter than
# the full video, so the sample must clear margin × floor for the video
# to clear the floor. Evenly spaced samples (intra-only sources, or any
# file with no detected scenes) carry no such bias — the sample is
# representative, so the ratio is ~1.0 and the big margin would over-cap
# the search and force a wasted refine re-encode. A small margin keeps
# the video centered in the band above the floor while leaving room for
# ratio noise.
#
# This is a COLD-START cushion, not a belief about the ratio: evenly-spaced
# files roll their measured ratios into their own cohort (see cohort_keys
# in core/calibrate.py), and once that cohort exists it supersedes this
# margin and shrinks toward the structural 1.0 instead. Leaving the cushion
# in the shrink target held a real file's floor threshold 9% above the
# truth, which capped its search a step early and bought a second full
# encode.
EVEN_SAMPLE_MARGIN = 1.05

# Lower bound for the complexity-derived sample→full margin (see
# complexity_bias_margin in core/sampling.py). For scene-selected samples
# the bias the floor search needs — how much hotter the sampled (hottest)
# scenes encode than the whole file — is estimated per file from the
# packet-stat complexity spread instead of the fixed cold-start margin.
# This floor caps how far that estimate may tighten the margin, bounding
# the downside when the source-codec complexity proxy under-reads the true
# AV1 bitrate bias (the two-sided refine loop still backstops any floor
# miss). It sits above EVEN_SAMPLE_MARGIN: a scene-selected sample is
# never as representative as an evenly-spaced one.
COMPLEXITY_MARGIN_FLOOR = 1.10

# Full-encode VMAF this far above target is treated as wasted bitrate worth
# a re-encode at higher CQ (unless the bitrate floor is what's holding CQ
# down). Also caps the search loop's acceptance band and bounds the
# skip-existing acceptance band for outputs that predate the
# completed-search marker. 0.5 trades roughly one extra full encode per
# overshooting file for ~5-10% smaller output (1 CQ step ≈ 11% bitrate).
VMAF_OVERSHOOT = 0.5

# Structural cold-start sample→full VMAF offset for a FULLY
# complexity-biased sample. The sample is cut from the file's hardest
# scenes, so at equal quantizer it scores systematically LOW against the
# full encode; aiming the sample search with a zero offset lands the
# first full encode high and the refine loop pays a whole re-encode to
# walk it back down. The cohort average supersedes this as evidence
# accumulates (calibration_offset blends the cohort toward this center,
# not toward 0). Field-measured true offsets so far: -0.58, -0.79, -1.10
# (mean -0.82) — a -0.5 prior left two of those three cold files landing
# above the acceptance band and re-encoding. -0.75 centers the observed
# range while staying a notch shallow of the mean.
#
# How biased a file's selection actually came out varies, so this is the
# value at REFERENCE bias, scaled down per file by
# calibrate.scene_offset_center: a source whose hottest scenes barely
# clear its own average is evenly sampled in all but name and gets an
# offset near 0. Charging one such file the full -0.75 aimed its search
# a step low and cost a 41-minute re-encode (its measured bias was 1.03
# against a true offset of +0.04). Evenly-spaced samples are
# representative by construction and keep a center of 0.
SCENE_OFFSET_PRIOR = -0.75

# Generic cold-start bitrate-decay slope d(log kbps)/d(quantizer) for the
# floor model: ±6 quantizer steps ≈ 2× bitrate. Used until measured
# probes (or an engine cohort's learned decay — see core/calibrate.py)
# refine it.
#
# How a nominal quantizer maps to bitrate is encoder physics, so each
# engine states its own (Engine.default_decay); this is the fallback and
# the value av1q's integer CQ grid uses. Nothing shared may assume it —
# blending Essential's cohort toward it taxed that engine's early files.
DEFAULT_BITRATE_DECAY = math.log(2) / 6

# Least quantizer distance between the two encodes a bitrate decay is
# read off, in the search's floor model and in the refine loop's refit.
# An encoder's rate curve is not smooth from one quantizer index to the
# next, and SVT-AV1-Essential's quarter step is one index. On two real
# sources through that engine, encodes a quarter step apart differed by
# 0.3% to 2.7% in bitrate where the curve gives 1.4%, so the decay read
# off two neighbours ran from 0.2 to 1.9 times the true one, and under
# DECAY_MIN at its lowest. One whole step apart the reading stayed
# within 0.8 to 1.2 times. av1q's integer grid never holds two points
# closer than this, so nothing changes there.
DECAY_MIN_SPAN = 1.0

# Cold-start VMAF points per quantizer step, before two probes have
# measured the local slope. It only sizes the first jump: the search
# refits from every probe pair, and a bound landing sized by this guess
# is never taken as proof (the min_q short-circuit in core/search.py
# waits for a measured slope). The refine loop starts from it too when
# neither this run's search nor the file's calibration measured one.
DEFAULT_VMAF_SLOPE = 0.5

# Range a measured VMAF slope is clamped into, one range for the search,
# the refine loop and the stored calibration. A jump is error ÷ slope,
# so the floor caps a jump at 10× the error and the ceiling keeps a
# noisy steep reading from shrinking the jump to nothing.
VMAF_SLOPE_MIN = 0.1
VMAF_SLOPE_MAX = 1.5

# Floor-bound mode: a seed that clears the target by at least
# FLOOR_BOUND_VMAF_MARGIN while its bitrate sits under
# FLOOR_BOUND_KBPS_RATIO × the floor threshold is a bitrate problem, not
# a quality one, so the search stops measuring VMAF on the probes that
# walk down to the floor. The margin is what makes the skip safe: every
# later probe sits at a lower quantizer and scores higher still, and the
# chosen one is measured once at the end.
FLOOR_BOUND_VMAF_MARGIN = 2.0
FLOOR_BOUND_KBPS_RATIO = 0.80

# A re-encode predicted to trim less than this fraction of bitrate costs
# more than it buys — the full-file search endgame and the refine loop
# both accept the current point instead. The same economics waive a
# shortfall this close under the floor, in the full-file search, the
# refine loop and final selection alike: lifting bitrate by less buys
# nothing either. Sample probes are cheap and are never snapped or
# waived: there the extra probe still shrinks the final encode.
ENDGAME_SNAP_GAIN = 0.03

# Chunked full encodes (core/chunks.py). A full encode is split into
# pieces of about CHUNK_TIME seconds, each encoded by its own encoder
# process, several at once, then joined. A finished piece survives a kill,
# so an interrupted encode loses only the pieces in flight. Sources at
# least RESUMABLE_MIN_DURATION long are always split, for that resume;
# shorter ones only when more than one encoder runs, for the speed. With
# one encoder below the gate the split buys nothing a single pass lacks.
# Cuts land on the first source keyframe at or after each multiple of
# CHUNK_TIME, so real pieces run a little over. Each seam starts a new
# encoder keyframe and lookahead, a small size cost that 60s keeps near
# one keyframe a minute, while a kill loses about a minute per encoder.
RESUMABLE_MIN_DURATION = 900.0
CHUNK_TIME = 60

# Logical threads per encoder when the run picks its encoder count
# (--workers overrides it). SVT-AV1 sizes its own thread pool from the
# machine's core count and uses about 16 cores well at 1080p on presets
# 4 to 6 (its own FAQ), so a 32-thread machine runs two encoders at once
# and a 16-thread one keeps a single encoder.
WORKER_THREADS = 16

# Scaled-down sampling plan for short files. Files at or under the
# configured plan's threshold used to fall straight to full-file search,
# where every probe is a full encode; mini-samples keep probes cheap for
# sources still long enough to amortize the final encode + verify that
# the sample path adds on top. MIN_RATIO is that amortization gate:
# unless the source runs longer than ratio × what the clips cut (lead-ins
# included, as SAMPLE_MIN_RATIO), each probe nearly encodes the whole
# file anyway and full-file search is strictly cheaper.
MINI_SAMPLE_COUNT = 3
MINI_SAMPLE_DURATION = 2.0
MINI_SAMPLE_MIN_RATIO = 2.5

# Duration-aware scaling for the standard sampling plan. A fixed sample
# count captures a fixed slice of runtime, so an hours-long feature is
# sampled at a small fraction of a short clip's coverage — too few distinct
# scenes to represent the film's full complexity range, which pushes the
# search onto its expensive full-file refine backstop (a whole re-encode)
# whenever the sample estimate misses. The sampled scene COUNT therefore
# grows with duration; clip length stays fixed (6s already spans multiple
# GOPs — variety comes from more scenes, not longer ones). Growth is
# logarithmic off SAMPLE_SCALE_REF, the reference runtime the base count
# (cfg["sample_count"], i.e. --samples) is tuned for: the base band is
# unchanged at/below the reference, then +SAMPLE_SCALE_K scenes per
# doubling of duration, capped at SAMPLE_COUNT_MAX so search cost stays a
# small fraction of a long encode. --samples is the base the curve scales
# up FROM, so raising it shifts the whole curve; a base at or above the cap
# pins the count flat (clamp with lo >= hi returns lo).
SAMPLE_SCALE_REF = 600.0
SAMPLE_SCALE_K = 4.0
SAMPLE_COUNT_MAX = 24
