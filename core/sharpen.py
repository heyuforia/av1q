"""Pre-encode sharpening through ffmpeg's cas filter (AMD FidelityFX
Contrast Adaptive Sharpening), at SHARPEN_STRENGTH unless --sharpen sets
another strength or 0 for off.

The encoder is fed the sharpened picture, and the VMAF reference is
sharpened the same way at the same point of its chain, so the target
measures fidelity to what was encoded. Scored against the unsharpened
source instead, the standard VMAF models credit the sharpening itself
(Netflix's "enhancement gain", the reason the NEG models exist), and the
search would spend that credit on a higher quantizer.
"""

from .color import to_format


def parse_strength(raw):
    """--sharpen as typed -> cfg['sharpen']: None when absent or zero
    (off), else rounded to two decimals so 0.5 and 0.50 are one setting.
    Raises ValueError outside cas's 0-1, nan included."""
    if raw is None:
        return None
    if not 0 <= raw <= 1:
        raise ValueError(raw)
    return round(raw, 2) or None


def sharpen_token(strength):
    """Filename and cache-key token for a strength ('' when off), e.g.
    '_sharp0.5'. The launchers round the strength to two decimals, so
    one strength always spells one token."""
    return f"_sharp{strength:g}" if strength else ""


# cas runs at 14 bits, in the picture's own layout: ffmpeg takes from a
# format list the one nearest to the frame it gets, so a 4:2:2, 4:4:4
# or grey picture keeps its layout. No RGB layout: a chain converts an
# RGB picture to 4:4:4 at its head (color.yuv_filter).
#
# cas cuts each result down to a whole number, never to the nearest one
# (vf_cas.c), in every plane. At the 8 bits of a common source that
# takes half a step off the brightness and off both color planes on
# average, and two low color planes are a green tint: about 1.6 of 255
# off red and blue on a real file. The metric reads brightness only, so
# no score shows it. At 14 bits the cut is 1/64 of that. Not 16:
# swscale's dither rows for a step down of 7 and 8 bits hold half the
# range they need (swscale_unscaled.c), so 16 to 8 bits loses a quarter
# step again. The step from 14 bits down to 10, and the one from 10 to
# 8, lose nothing on average.
_CAS_FORMATS = "yuv420p14le|yuv422p14le|yuv444p14le|gray14le"

# The sharpened picture leaves at 10 bits, the deepest any encode here
# takes, in the same layout. Every chain then holds the same samples:
# the VMAF reference takes its 8 bits from exactly what the encoder was
# fed, by the step the encode it is scored against takes. Left at 14
# bits, the reference would get there in one dither and the encode in
# two, and the two would differ by a step on about 7% of the samples.
_OUT_FORMATS = "yuv420p10le|yuv422p10le|yuv444p10le|gray10le"


def sharpen_filter(meta):
    """The filters that sharpen this file's picture, or None when off:
    the step up to cas's bit depth (_CAS_FORMATS), cas, and the step
    down to 10 bits (_OUT_FORMATS), each of which keeps the range of a
    full-range picture (color.to_format). Every chain places them right
    after the crop: the bars the crop cuts are never sharpened, and the
    encoder and the VMAF reference see one operation."""
    strength = meta.get("sharpen")
    if not strength:
        return None
    return (
        f"{to_format(meta, _CAS_FORMATS)},cas=strength={strength:g}"
        f",{to_format(meta, _OUT_FORMATS)}"
    )
