"""One frame for every picture. Each chain that decodes a picture for
an encoder or for the metric opens on the fit, which gives every frame
the size and the pixel format of the first one.

A source can change its picture size part way through (clips joined
without a re-encode). ffmpeg then throws its filter graph away and
builds a new one, and everything a filter held is lost with it: the
frame the fps filter is holding, the first pts that setpts counts
from, and every score libvmaf has taken, so a measurement covers only
the stretch after the last change. An encode also stretches each later
size to the first one's, and libvmaf stops on a reference of another
size.

So the graph is kept (-reinit_filter 0) and its first filters take
whatever comes. scale and pad are two of the few filters built to get
a frame of another size (ffmpeg stops with an error when any other
filter gets one), so they must come before everything else. A frame of
another size keeps its shape and gets black bars, as a player shows
it. A crop therefore cuts the fitted frame, by the box that was found
on the picture's main size.

The frame is the first picture ffmpeg decodes from the chain's own
input (probe.picture_timing): never the header's size, since a picture
that carries a rotation reaches the chain upright, and never another
file's, since a sample is not coded as its source is.
"""

import re

# What pad can hold, as showinfo names it. A picture outside either
# list is not fitted and runs as ffmpeg itself handles it.
#
# The pixel formats it takes without a conversion: planar YUV and
# planar RGB, 8 to 16 bits.
_PAD_FORMATS = re.compile(r"(yuvj?4(20|22|44)p|gbrp)((9|10|12|14|16)le)?")
# The color matrices it can make black in ('unknown' is a frame that
# states none). pad turns its color into the picture's own matrix, and
# from ffmpeg 7.1 it stops the whole chain on a matrix it has no luma
# weights for (ictcp, smpte2085, the chroma-derived ones).
_PAD_MATRICES = frozenset((
    "unknown", "gbr", "bt709", "fcc", "bt470bg", "smpte170m", "smpte240m",
    "ycgco", "bt2020nc", "bt2020c",
))


def frame_facts(timing):
    """A picture_timing reading as the meta keys the fit reads."""
    return {
        "picture_size": timing["size"], "picture_fmt": timing["fmt"],
        "picture_matrix": timing["matrix"],
    }


def _frame(meta):
    """(width, height, pixel format) of the frame to fit to, or None
    when the picture is not fitted: its first frame is unknown, has an
    odd side, or is in a format or a color matrix pad cannot hold.

    pad rounds its size down to the chroma grid and then refuses a
    frame larger than itself, so an odd side would stop the chain.
    """
    size, fmt = meta.get("picture_size"), meta.get("picture_fmt")
    if not size or not fmt or not _PAD_FORMATS.fullmatch(fmt):
        return None
    if meta.get("picture_matrix") not in _PAD_MATRICES:
        return None
    w, h = size
    if w % 2 or h % 2:
        return None
    return w, h, fmt


def fit_input(meta):
    """The input options a fitted chain's source takes: its graph is
    kept when a frame's size or format changes, since fit_filter takes
    such a frame."""
    return ["-reinit_filter", "0"] if _frame(meta) else []


def fit_filter(meta):
    """The filters a chain must open on, or None when the picture is
    not fitted (_frame).

    scale shrinks or grows a frame of another size to the largest even
    size of its own shape inside the frame, and converts one of another
    pixel format. pad centers the result on black, sized again for each
    frame (eval=frame). format pins the pixel format to the first
    frame's: without it ffmpeg would make the encoder's bit-depth
    conversion in this scale, ahead of the sharpening, where it
    otherwise makes it at the end of the chain. A frame already at the
    size and the format passes through all three with its samples
    untouched, so a source of one size encodes and scores as without
    them.
    """
    frame = _frame(meta)
    if not frame:
        return None
    w, h, fmt = frame
    return (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease"
        f":force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:eval=frame"
        f",format={fmt}"
    )
