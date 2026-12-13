"""The color of the picture an encoder is fed: its matrix and its range
(fed_color), and the filter steps that make every chain's picture hold
them.

An encoder writes the matrix and the range it is told into the stream,
whatever the picture holds, and a player reads the picture by them. A
picture that holds another range shows lifted or crushed blacks, and
one that holds another matrix shows wrong colors, on every frame. No
score shows either: the metric compares two pictures and reads no flag.

Left alone, ffmpeg decides what the picture holds, and the answer
moves with the build, with the source's layout and with the output's
own options:

  - An RGB-coded source cannot stay RGB. Both encoders take 4:2:0
    only, and AV1 allows the matrix that names RGB planes (identity)
    at 4:4:4 only. ffmpeg would convert at the chain's end, by a matrix
    and a range that nothing states. So a chain converts such a
    picture itself, at its head (yuv_filter), and from there on it is
    the chain of a YUV source.

  - A full-range picture can lose its range in any pixel format
    conversion. Before ffmpeg 7.0 a converter that is told no range
    makes limited range, for every format but the yuvj ones. From 7.0
    the filter graph carries the range, but only for a picture of
    three YUV planes: a grey picture has none there, and a converter
    still makes limited range of it. So each conversion a chain asks
    for states the range of a full-range picture (to_format).
"""

import re

from .probe import UNTAGGED

# ffmpeg's names for the pixel formats that hold RGB samples. Each
# spells its plane or byte order with rgb, bgr or gbr (gbrp10le, bgr0,
# rgba64le, x2rgb10le), and pal8 is RGB through its palette. The bayer
# formats spell a sensor pattern with the same letters.
_RGB_FORMAT = re.compile(r"^(?!bayer).*(rgb|bgr|gbr)|^pal8$")

# The matrix and the layout an RGB picture is converted to. BT.709 at
# limited range is what a player assumes of an HD video, and the flags
# state both, so a picture of any size is read right. 4:4:4 at 10 bits
# keeps every color sample for the crop and the sharpening, and the
# chain's end makes the encoder's 4:2:0 once.
_RGB_MATRIX = "bt709"
_RGB_TARGET = "yuv444p10le"


def rgb_coded(pix_fmt):
    """True when a pixel format, by ffmpeg's name, holds RGB samples."""
    return bool(_RGB_FORMAT.search(pix_fmt or ""))


def fed_color(meta):
    """(primaries, transfer, matrix, range) of the picture this file's
    chains feed an encoder, by ffprobe's names, each '' when the source
    states none.

    The source's own, with two exceptions. An RGB-coded source is fed
    as BT.709 at limited range (yuv_filter). And a name that states
    nothing ('reserved') or that no YUV picture can hold ('gbr') is ''
    too: ffmpeg refuses each as an option value, and the encoder then
    keeps its unspecified default.

    Read from the file's header format, never from a chain's own frame:
    a search source made from an RGB file is fed as its file is.
    """
    cp, ct, cs, cr = (
        "" if meta.get(k, "") in UNTAGGED else meta.get(k, "")
        for k in ("cp", "ct", "cs", "cr")
    )
    if rgb_coded(meta.get("pix_fmt")):
        return cp, ct, _RGB_MATRIX, "tv"
    return cp, ct, "" if cs == "gbr" else cs, cr


def ffmpeg_color_args(meta):
    """fed_color as ffmpeg's output options, for an encoder that runs
    inside ffmpeg. Stated outright: an RGB picture's frames carry no
    matrix out of yuv_filter before ffmpeg 7.0."""
    cp, ct, cs, cr = fed_color(meta)
    args = []
    if cp and ct:
        args += ["-color_primaries", cp, "-color_trc", ct]
    if cs:
        args += ["-colorspace", cs]
    if cr:
        args += ["-color_range", cr]
    return args


def full_range(meta):
    """True when the picture this file's chains feed an encoder is full
    range."""
    return fed_color(meta)[3] == "pc"


def yuv_filter(meta):
    """The filters that make a chain's RGB picture the YUV picture
    fed_color states, or None for a chain whose picture is YUV already.

    Read from the chain's own first frame (core.fit), since a search
    source can be coded another way than its file. It goes right after
    the fit: pad holds planar RGB, and every later filter then gets one
    layout. scale is told the matrix and the range outright. An RGB
    frame states neither, and the converter's own defaults are the ones
    that moved with the build.
    """
    if not rgb_coded(meta.get("picture_fmt") or meta.get("pix_fmt")):
        return None
    return (
        f"scale=out_color_matrix={_RGB_MATRIX}:out_range=tv"
        f",format={_RGB_TARGET}"
    )


def to_format(meta, formats):
    """The filters that take this file's picture to one of `formats`
    (ffmpeg takes the one nearest to the frame): a plain format step,
    which ffmpeg converts for, or for a full-range picture a scale that
    is told to keep the range.

    The stated scale makes the same samples as ffmpeg's own converter
    does where that one keeps the range, so a full-range source
    encodes as it did on a build that carried the range.
    """
    if full_range(meta):
        return f"scale=out_range=pc,format={formats}"
    return f"format={formats}"
