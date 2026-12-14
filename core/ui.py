"""Terminal presentation: ANSI colors, shared glyphs, and small formatters.

Importing this module initializes colorama (or enables VT processing on
Windows) and makes the output streams redirect-safe, exactly once, for
every launcher.
"""

import math
import os
import sys

try:
    from colorama import init as colorama_init
    colorama_init()
except ImportError:
    if os.name == "nt":
        os.system("")


def _redirect_safe_streams():
    """Let every print survive a redirect. A Windows console stream is
    Unicode-capable, but stdout sent to a file or a pipe falls back to
    the locale codec (cp1252), which cannot encode the glyphs on every
    result line — the first ✓ would raise UnicodeEncodeError and end the
    run. Redirected streams are reopened as UTF-8 (what a log should be
    anyway); every stream prints through an unencodable character
    instead of dying on it.
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


_redirect_safe_streams()


GREEN = "\033[38;5;46m"
ORANGE = "\033[38;5;208m"
PURPLE = "\033[38;5;141m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CHECK = f"{GREEN}✓{RESET}"
CROSS = f"{RED}✗{RESET}"
MIDDOT = "·"

WIDTH = 76    # columns a phase rule and a one-line file header fill
PAD = "    "  # indent of every line inside a file's block
KEY_W = 10    # width of the key column on a keyed line
BAR_W = 40    # cells of the size bar in a result block


def fmt_time(seconds):
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s" if m else f"{s}s"


def fmt_size(n):
    """Human-readable byte size: GB at/above 1e9, otherwise MB."""
    return f"{n / 1e9:.2f}GB" if n >= 1e9 else f"{n / 1e6:.1f}MB"


def vmaf_pass_color(mean, target, tol):
    """GREEN when a VMAF mean meets target within tolerance, else no color."""
    return GREEN if mean >= target - tol else ""


class _Screen:
    """What the layout must remember between two prints: the phase
    heading not yet printed, whether the open phase is a table of
    probes, and whether a status line sits unfinished on the cursor's
    line."""

    def __init__(self):
        self.phase = None     # name of the phase set last
        self.heading = None   # its heading line, until it is printed
        self.probes = False
        self.status = False


_screen = _Screen()


def phase(name, note="", probes=False, color=ORANGE):
    """Start a named phase. Its heading prints with the phase's first
    line, after one blank line, so a phase with nothing to say leaves
    no heading and no gap. The same name again changes nothing.

    probes marks a phase whose lines are rows of the probe table: a
    full encode there draws its bar in the row's place and leaves no
    line of its own (encode_line)."""
    if _screen.phase == name:
        return
    _screen.phase = name
    _screen.heading = _heading("  ", name, note, color)
    _screen.probes = probes


def _heading(indent, name, note, color):
    """A block's heading: its name, a dim note, and a rule out to
    WIDTH."""
    plain = len(indent) + len(name) + (1 + len(note) if note else 0)
    head = f"{indent}{color}{BOLD}{name}{RESET}"
    if note:
        head += f" {DIM}{note}{RESET}"
    return f"{head} {DIM}{'─' * max(3, WIDTH - plain - 1)}{RESET}"


def batch_head(name):
    """The heading of the block that closes the run, after one blank
    line. It belongs to no file, so it starts at the margin."""
    reset()
    print(f"\n{_heading('', name, '', GREEN)}")


def probes_open():
    """True inside a phase whose lines are probe-table rows."""
    return _screen.probes


def begin():
    """Make the cursor's line ready for a new line of output: erase an
    unfinished status and print a pending phase heading. Everything
    that writes a line calls this first."""
    if _screen.status:
        sys.stdout.write("\r\033[K")
        _screen.status = False
    if _screen.heading:
        print(f"\n{_screen.heading}")
        _screen.heading = None


def reset():
    """Forget the open phase: the next line belongs to no phase. A
    heading still pending is dropped, an unfinished status erased."""
    _screen.heading = None
    begin()
    _screen.phase = None
    _screen.probes = False


def label(tag):
    """The dim, left-aligned key that opens a keyed line; the column
    width keeps the values aligned. An empty tag is the continuation of
    the line above."""
    return f"{PAD}{DIM}{tag:<{KEY_W}}{RESET}"


def row(tag, text):
    """A keyed line of the open phase."""
    begin()
    print(f"{label(tag)}{text}")


def line(text):
    """A line of the open phase with no key."""
    begin()
    print(f"{PAD}{text}")


def note(text):
    """A dim line of the open phase with no key."""
    line(f"{DIM}{text}{RESET}")


def verdict(ok, text):
    """A check or cross line: how a file, or a step of it, ended."""
    line(f"{CHECK if ok else CROSS} {text}")


def problem(text):
    """A red line for a failure the file can go on after."""
    line(f"{RED}{text}{RESET}")


def status(text):
    """Show what a silent step is doing, on a terminal only. The line
    has no newline, and the next line of output erases it."""
    if not sys.stdout.isatty():
        return
    begin()
    sys.stdout.write(f"{PAD}{DIM}{text}{RESET}")
    sys.stdout.flush()
    _screen.status = True


def file_head(idx, total, name, info=""):
    """The line that opens a file's block, after one blank line. The
    source facts share it when both fit in WIDTH, else they take the
    next line."""
    reset()
    head = f"{idx}/{total}  {name}"
    print(f"\n{PURPLE}{BOLD}{head}{RESET}", end="")
    if info:
        gap = "  " if len(head) + 2 + len(info) <= WIDTH else "\n"
        print(f"{gap}{DIM}{info}{RESET}", end="")
    print()


# The probe table: one row per measured encode, in every phase that
# holds one, so a sample probe, the verify and a refine step line up.
_Q_W, _VMAF_W, _P5_W, _SIZE_W, _KBPS_W = 8, 6, 8, 9, 8


def probe_lead(q):
    """The quantizer cell that opens a probe row, and the bar or the
    status that stands in its place while the probe runs."""
    return f"{PAD}{BOLD}{q:<{_Q_W}}{RESET}"


def probe_head(qname):
    """The probe table's column headings."""
    note(
        f"{qname:<{_Q_W}}{'VMAF':>{_VMAF_W}}{'P5':>{_P5_W}}"
        f"{'size':>{_SIZE_W}}{'kbps':>{_KBPS_W}}"
    )


def probe_status(q, text):
    """A probe row's stand-in while its measurement runs (status)."""
    if not sys.stdout.isatty():
        return
    begin()
    sys.stdout.write(f"{probe_lead(q)}{DIM}{text}{RESET}")
    sys.stdout.flush()
    _screen.status = True


def probe_row(q, vm, size, kbps, color="", skipped=False, note=""):
    """One row of the probe table. color paints the VMAF mean (the
    pass color of a full encode). A mean that is not a number reads as
    skipped when no measurement was asked for, else as unmeasured (its
    reason is already printed). note follows the last column."""
    if math.isfinite(vm["mean"]):
        scores = (
            f"{BOLD}{color}{vm['mean']:>{_VMAF_W}.2f}{RESET}"
            f"{vm['p5']:>{_P5_W}.2f}"
        )
    else:
        text = "VMAF skipped" if skipped else "unmeasured"
        scores = f"{DIM}{text:>{_VMAF_W + _P5_W}}{RESET}"
    begin()
    print(
        f"{probe_lead(q)}{scores}{fmt_size(size):>{_SIZE_W}}"
        f"{kbps or '':>{_KBPS_W}}{f'  {note}' if note else ''}"
    )


def bar_parts(parts):
    """The dim readouts that follow a progress bar's percentage."""
    return f"  {DIM}{f' {MIDDOT} '.join(parts)}{RESET}" if parts else ""


def size_rows(before, after):
    """The size lines of a result block: one bar whose filled part is
    the share of the source that is left, then both sizes."""
    share = after / before if before else 1.0
    if after < before:
        filled = max(1, round(BAR_W * share))
        bar = (
            f"{GREEN}{'█' * filled}{RESET}"
            f"{DIM}{'░' * (BAR_W - filled)}{RESET}"
        )
        change = f"{GREEN}{BOLD}{(1 - share) * 100:.1f}% smaller{RESET}"
        sizes = (
            f"{BOLD}{fmt_size(after)}{RESET} {DIM}left of{RESET}"
            f" {fmt_size(before)}"
        )
    else:
        bar = f"{RED}{'█' * BAR_W}{RESET}"
        change = f"{RED}{BOLD}{(share - 1) * 100:.1f}% larger{RESET}"
        sizes = (
            f"{BOLD}{fmt_size(after)}{RESET} {DIM}against{RESET}"
            f" {fmt_size(before)}"
        )
    row("size", f"{bar}  {change}")
    row("", sizes)


def quality_text(vm, target, tol):
    """The quality line of a result block: the full encode's VMAF, how
    far it sits from the target, and P5. The mark is the tolerance's
    verdict, so a score a hair under the target still passes."""
    mean = vm["mean"]
    if not math.isfinite(mean):
        return f"VMAF {DIM}unmeasured{RESET}"
    gap = mean - target
    side = f"over by {gap:.2f}" if gap >= 0 else f"under by {-gap:.2f}"
    return (
        f"VMAF {BOLD}{vmaf_pass_color(mean, target, tol)}{mean:.2f}{RESET}"
        f"   {CHECK if mean >= target - tol else CROSS}"
        f" {DIM}target {target:.1f}, {side} {MIDDOT} P5 {vm['p5']:.2f}{RESET}"
    )


def bitrate_text(kbps, floor=0):
    """The bitrate line of a result block: the video bitrate and, when
    the picture size has a floor, how far it sits from it. A bitrate
    under the floor gets no cross: the search accepts a small shortfall
    on purpose, and this line must not call that result a failure."""
    text = f"{BOLD}{kbps} kbps{RESET}"
    if not floor:
        return text
    pct = abs(kbps / floor - 1) * 100
    gap = f"{pct:.0f}%" if pct >= 1 else "less than 1%"
    if kbps >= floor:
        return f"{text}   {CHECK} {DIM}floor {floor}, over by {gap}{RESET}"
    return f"{text}   {ORANGE}floor {floor}, under by {gap}{RESET}"
