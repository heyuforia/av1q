"""Engine interface: every behavior that legitimately differs between
the encode pipelines, behind one explicit surface.

The shared brain (search, refine, pipeline) must consume ONLY this
interface. Anything engine-specific that leaks outside core/engines/ is
a bug; a new encoder back-end is a new module here — never a fork of
the brain. Each engine's cache `sig` and key formats are frozen: caches
written before and after the package split must stay interchangeable.
"""

from ..constants import DEFAULT_BITRATE_DECAY
from ..fit import frame_facts
from ..probe import picture_timing, probe_hdr_metadata
from ..segments import mux_states_hdr10


class Grid:
    """Quantizer-grid arithmetic.

    av1q searches integer CQs; av1q-essential searches quarter-step
    CRFs. All search/refine stepping goes through a Grid so the brain
    stays grid-agnostic. Bounds (min/max, floors, caps) are themselves
    always on-grid, which makes quantize-then-clamp equivalent to
    clamp-then-quantize — the brain relies on that.
    """

    step = None  # distance between adjacent grid points

    def quantize(self, v):
        """Snap v to the nearest grid point (the grid's native type)."""
        raise NotImplementedError

    def fmt(self, q):
        """Stable string for filenames and cache keys ('30', '23.25')."""
        raise NotImplementedError

    def fmt_delta(self, d):
        """Signed string for a quantizer jump ('+3', '-0.75')."""
        raise NotImplementedError

    def floor(self, v):
        """Largest grid point <= v."""
        raise NotImplementedError

    def ceil(self, v):
        """Smallest grid point >= v."""
        raise NotImplementedError

    def span(self, lo, hi):
        """All grid points from lo to hi inclusive."""
        raise NotImplementedError


class Engine:
    """One encoder back-end.

    Attributes and methods are consumed by the shared search/refine/
    pipeline brain. Implementations delegate to plain functions in their
    module so those functions stay directly importable (the launchers
    re-export them as public API).
    """

    sig = None              # per-file cache signature — FROZEN forever
    qname = None            # quantizer label in output: "CQ" / "CRF"
    banner = None           # startup banner name
    banner_extra = ""       # dim suffix after the banner name
    grid = None
    vmaf_key_base = None    # full-encode VMAF cache key: "full" / "vmaf"
    # How a full encode's frames are matched with the source's for VMAF
    # (vmaf.measure_vmaf). "grid": the encode was made from a
    # constant-rate feed of the source, and the reference is re-timed
    # onto that grid. "time": the encode holds each source frame at its
    # own time, and each is scored against the source frame nearest in
    # time. The wrong one scores a sound encode low with no error.
    vmaf_full_pair = None
    sample_ext = None       # container for sample probe encodes
    # Leftover temp names swept at startup (output dir + shared cache
    # root). Only names THIS engine writes — dest-derived or hash-named —
    # never a bare "*.tmp.mkv": both pipelines may share an output
    # folder, and a loose glob would delete the other pipeline's
    # in-flight temp mid-encode.
    tmp_patterns = ()
    # ffmpeg components the run cannot do without, checked once at
    # launch against the resolved build. Without the check a build
    # lacking one fails every file only after its scene scan and sample
    # extraction were already paid for.
    ffmpeg_encoders = ()
    ffmpeg_filters = ()
    rec_q_key = None        # quantizer field in the `recommended` block
    rec_bound_keys = ()     # (min, max) field names in `recommended`
    rec_extra_keys = ()     # extra cfg keys the `recommended` block covers
    seed_key = None         # cfg key holding the user seed quantizer
    seed_prompt_hint = None  # dim hint in the interactive seed prompt
    cal_q_key = None        # quantizer field in the calibration block
    chunk_ext = None        # container of a full encode's piece files
    # True when ffmpeg hands the encoder the HDR10 static metadata of
    # the first frame it decodes, so a failed read still leaves the
    # encode that copy. Without it a failed read would ship the encode
    # with none.
    hdr10_passthrough = False

    # Cold-start d(log kbps)/d(quantizer) for the floor model, before this
    # file's probes or the engine cohort have measured it. Encoder physics,
    # not policy: an engine whose quantizer scale is flatter than the
    # generic ln2/6 must say so, or every file of a young cohort is aimed
    # with a curve twice as steep as its encoder's and pays extra probes.
    default_decay = DEFAULT_BITRATE_DECAY

    def cache_root(self, cfg):
        """Per-pipeline cache directory (never shared between engines)."""
        raise NotImplementedError

    def calibration_root(self, cfg):
        """Per-pipeline home of the cross-file calibration (never shared
        between engines). Outside the cache on purpose: the cache holds
        facts about files already done and is deleted freely, while this
        holds what they taught about the library and the encoder."""
        raise NotImplementedError

    def q_bounds(self, cfg):
        """(min, max) quantizer bounds from cfg, in grid-native type."""
        raise NotImplementedError

    def seed_override(self, cfg):
        """User-provided seed quantizer, or None for automatic."""
        raise NotImplementedError

    def parse_user_q(self, raw):
        """Parse interactive seed input; raises ValueError when invalid."""
        raise NotImplementedError

    def signature(self, cfg, crop=None):
        """Tag covering everything that changes encoder output at one q."""
        raise NotImplementedError

    def setup(self, cfg):
        """Discover required/optional tool binaries before processing.
        Raises OSError (FileNotFoundError for a missing required binary)
        when the engine cannot run here; the message is printed as is."""
        raise NotImplementedError

    def launch_notes(self, cfg):
        """Dim lines printed under the banner, after setup: what this run
        found that the banner cannot name, such as the binary it runs.
        Default: none."""
        return ()

    def make_dirs(self, cfg):
        """Create engine-specific cache directories (input/output dirs
        are the pipeline's job). Default: nothing extra."""

    def gate(self, source, meta):
        """Reason string when this engine cannot process the source
        (e.g. VFR for the Y4M pipe), else None."""
        return None

    def prepare_meta(self, source, meta, cfg):
        """Source facts read once per file, before any encode of it.
        Returns the note the file's hdr line prints, or None for none.

        Default, first: how ffmpeg itself decodes the picture, from one
        decode of its first frame (picture_timing), as
        meta["picture_start"], ["picture_start_pts"], ["picture_rate"]
        and the frame every chain fits the picture to (core.fit): its
        ["picture_size"], ["picture_fmt"] and ["picture_matrix"]. The
        start and the rate are what an engine whose encoder is fed
        through a pipe needs: the pipe carries no timestamps, so the
        feed's rate and the picture's start against the audio, restored
        at the mux, come from here.
        Raises when the source decodes no frame, which no encode of it
        could survive either.

        Then the HDR10 static metadata (meta["mastering"] and
        meta["cll"], None when absent, in probe_hdr_metadata's form),
        which every engine states to its encoder itself, and the final
        mux to the container. No encoder finds it alone: the Y4M pipe
        carries none, and ffmpeg hands libsvtav1 only what its first
        decoded frame carries. A failed read raises, stopping the file,
        unless the engine has hdr10_passthrough to fall back on. An
        engine that reads more calls this too."""
        timing = picture_timing(source)
        meta["picture_start"] = timing["start"]
        meta["picture_start_pts"] = timing["start_pts"]
        meta["picture_rate"] = timing["rate"]
        meta.update(frame_facts(timing))
        meta["mastering"] = meta["cll"] = None
        if not meta["hdr"]:
            return None
        try:
            meta["mastering"], meta["cll"] = probe_hdr_metadata(source)
        except RuntimeError as e:
            if not self.hdr10_passthrough:
                raise RuntimeError(
                    f"HDR10 static metadata could not be read ({e}), and"
                    f" this encode would carry none, so the file is stopped"
                ) from None
            return (
                f"static metadata could not be read ({e}),"
                f" the encode keeps only what ffmpeg passes on"
            )
        if not (meta["mastering"] or meta["cll"]):
            return "no static metadata in the source"
        if mux_states_hdr10():
            return "static metadata carried over"
        return (
            "static metadata carried over to the AV1 stream"
            " (the MKV header copy needs ffmpeg 9.0)"
        )

    def prep_sample(self, concat, meta, cfg):
        """Turn the raw sample concat into this engine's search source
        (or None on failure). Default: use the concat as-is."""
        return concat

    def encode(self, source, dest, meta, q, cfg,
               show_progress=False, resumable=False, job=None):
        """Encode source to dest at quantizer q.

        resumable=True marks a full-file output encode (sample probes
        never set it): the engine hands it to core.chunks.encode_full,
        which encodes the picture as resumable pieces through the chunk
        seams below, and dest gets the source's audio, subtitles, fonts
        and chapters beside it.

        job is a sample probe's core.chunks Job (core.chunks.encode_probe
        supplies it; a full encode makes one per piece itself): every
        process the probe starts goes to job.track and its progress to
        job.report, as in encode_chunk."""
        raise NotImplementedError

    # The chunk seams core.chunks drives. A piece is a core.chunks.Piece,
    # or None for the whole picture in one piece, which runs exactly the
    # engine's single-pass encode.

    def chunk_identity(self, meta, cfg):
        """What this engine's pieces depend on beside its signature, the
        quantizer and the plan, as a JSON dict for the work dir's
        identity; None when this source cannot be split, and every full
        encode of it runs as one piece."""
        raise NotImplementedError

    def encode_chunk(self, source, out, meta, q, cfg, piece, job):
        """Encode one piece of the picture to `out` (a chunk_ext file),
        present only once the encode finished cleanly. Every process it
        starts goes to job.track, so an abort can stop it, and progress
        to job.report as it goes. Raises on failure."""
        raise NotImplementedError

    def chunk_start_us(self, meta, piece, out):
        """Where a finished piece's picture starts on the joined
        timeline in µs, or None when `out` does not hold the span it was
        cut for."""
        raise NotImplementedError

    def mux_start_ms(self, meta):
        """The joined picture's start on the source's timeline, for the
        final mux. Default None: the picture file carries it."""
        return None

    def dst_name(self, stem, q, token, ext):
        """Output filename for a full encode (carries the crop token)."""
        raise NotImplementedError
