"""PTM post-processing: derived products built from the L3 Polarized Mosaics.

Stages are lettered -- PTM-a, PTM-b, ... -- each one a directory of files beside
`PTM` and each named for the stage it is, so `PTM-a` is what `write_ptma`
produces and a later `write_ptmb` would produce `PTM-b`.  This module holds the
shared machinery first (file selection by date, the quantities and operators the
stages are built from, header rescaling, the FITS write), then one section per
stage.  Stage parameters are prefixed with the stage: `PTMA_PCT`, `PTMA_RANK`
and so on.

A source PTM file holds a (3, 4096, 4096) cube whose leading axis runs over
(tB, pB, pB').


CONVENTIONS, shared by every stage
----------------------------------

MISSING DATA: the mosaics mark uncovered pixels with an exact 0 rather than a
NaN, and 41.9% of a native frame is uncovered.  A pixel is taken as missing when
every plane of its cube is bit-exactly zero (`missing_mask`) -- the mosaic's
coverage footprint, which is plane-agnostic and cannot be confused with a faint
real value, since a float32 measurement of order 1e-15 is never bit-exactly
zero.  Missing pixels travel as NaN through the filtering, so they are excluded
from every neighbourhood and every block, and are written back out as 0 (or as
NaN, with `nan_fill=True`) so each stage keeps PTM's own convention and
renderpunch reads it unchanged.

CAVEAT ON degree-pB: it is a magnitude, so it is positively biased wherever
noise dominates -- the Rice-distribution floor, roughly sigma * sqrt(pi/2) with
no signal at all.  In a sample v0m frame 42% of in-field pB pixels are negative,
i.e. noise-dominated over much of the field, and the in-field median of
degree-pB runs about 7x the median of pB.  The uncertainty arrays in these v0m
files are unusable for debiasing (median exactly 0, with isolated spikes seven
orders above the data), so what the stages carry is the raw biased magnitude,
which their low-order filtering pulls part of the way back down.  Treat
degree-pB as an upper bound on polarized brightness in the faint field.

The uncertainty HDU is never read by any stage -- it is unusable here, and
leaving it undecompressed saves a third of the read.


STAGE a -- PTM-a: a filtered (tB, degree-pB) pair
-------------------------------------------------

Reduces each PTM to a (2, N, N) cube of

    plane 0 : tB         -- total brightness, carried through unchanged
    plane 1 : degree-pB  -- sqrt(pB**2 + pB'**2), the polarized-brightness
                            magnitude, independent of polarization angle

and then applies two noise-suppressing steps, in this order:

  1. A spatial percentile filter, `pct = (size, percentile)`, default a 5 x 5
     window at the 20th percentile.  This is renderpunch's
     `_percentile_filter_nan`, reused rather than reimplemented so PTM-a filters
     exactly the way the render path's `medfilter=` does: non-finite pixels are
     left out of each neighbourhood instead of counted as zero, so the
     percentile keeps its meaning on a ragged coverage edge, and only
     already-valid pixels are rewritten, so the valid footprint is preserved
     rather than dilated.

  2. Decimation to `out_size` (default 2048, i.e. 2 x 2 quads) by keeping the
     `rank`-th smallest value of each block, default rank 1 -- the second
     smallest of each quad.  Like step 1 this is a low-order statistic: both
     steps are chosen to reject the bright outliers (stars, cosmic rays) that a
     mean would carry straight through, at the cost of a known low bias.
"""

from __future__ import annotations

import bisect
import datetime as _dt
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

# renderpunch.py lives one level up, beside the other ScratchProjects notebooks.
# Resolved from __file__ rather than the cwd so the pool's worker processes find
# it too, whatever directory they start in.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from renderpunch import _percentile_filter_nan          # noqa: E402


# ---------------------------------------------------------------------------
# Shared: selecting the files to process
# ---------------------------------------------------------------------------

PATTERN = 'PUNCH_L3_PTM_*_v0m.fits'      # files ptm_files() considers

# A PUNCH filename carries a YYYYMMDDHHMMSS stamp between underscores.  The
# fields are fixed-width, so a lexical sort of the names is also chronological.
# Every stage keeps its source's filename, so the same pattern and the same
# stamp parsing serve PTM, PTM-a, PTM-b and whatever follows.
_STAMP = re.compile(r'_(\d{14})_')

# Digits in a date bound -> the calendar unit that many digits names.  A bound
# is read as the whole of the period it spells out, so '2025' is the year,
# '202509' the month, '20250909' the day, and so on down to the second.
_UNITS = {4: 'year', 6: 'month', 8: 'day', 10: 'hour', 12: 'minute', 14: 'second'}
_FILL = '00000101000000'                 # pads a partial stamp to YYYYMMDDHHMMSS


def file_stamp(path):
    """The datetime a PUNCH filename's YYYYMMDDHHMMSS stamp names."""
    m = _STAMP.search(Path(path).name)
    if m is None:
        raise ValueError(f"no YYYYMMDDHHMMSS stamp in {Path(path).name!r}")
    return _dt.datetime.strptime(m.group(1), '%Y%m%d%H%M%S')


def _span(v):
    """The half-open [lo, hi) datetime span a date bound names.

    A bound is the whole of the period it spells out, however coarse: '2025' is
    that year, '2025-09' that month, '20250909' that day, '2025-09-09T04' that
    hour, and a full 14-digit stamp that one second.  Separators are ignored, so
    '2025-09-09' and '20250909' are the same bound.  A `datetime.date` is its
    day and a `datetime.datetime` is the instant itself.

    Returning a span rather than a single instant is what lets `ptm_files` treat
    `end` inclusively without any 23:59:59 arithmetic: the test is
    `lo(start) <= stamp < hi(end)`, so `end='2025-09-09'` keeps that whole day
    and `end='2025'` keeps all of 2025."""
    if isinstance(v, _dt.datetime):
        return v, v + _dt.timedelta(microseconds=1)
    if isinstance(v, _dt.date):
        lo = _dt.datetime.combine(v, _dt.time.min)
        return lo, lo + _dt.timedelta(days=1)

    digits = re.sub(r'\D', '', str(v))
    unit = _UNITS.get(len(digits))
    if unit is None:
        raise ValueError(
            f"cannot read {v!r} as a date bound: expected "
            f"{sorted(_UNITS)} digits (year .. second), got {len(digits)}")
    lo = _dt.datetime.strptime(digits + _FILL[len(digits):], '%Y%m%d%H%M%S')

    if unit == 'year':
        hi = lo.replace(year=lo.year + 1)
    elif unit == 'month':
        hi = (lo.replace(year=lo.year + 1, month=1) if lo.month == 12
              else lo.replace(month=lo.month + 1))
    else:
        hi = lo + _dt.timedelta(**{f'{unit}s': 1})
    return lo, hi


def ptm_files(src_dir, start=None, end=None, pattern: str = PATTERN):
    """The source files to process, in time order, within an optional date range.

    Works on any stage's directory, since each stage keeps its source's
    filenames -- point it at `PTM` to feed stage a, at `PTM-a` to feed a later
    stage, or at either to see what is already there.

    `start` and `end` are both inclusive and both optional -- `None` leaves that
    end unbounded, so no arguments at all means every file in `src_dir`.  Each
    is read as the whole of the period it names (see `_span`), which is usually
    what a date range is meant to say:

        ptm_files(SRC)                             every frame
        ptm_files(SRC, '2025-09-09')               that day 00:00 onward
        ptm_files(SRC, '2025-09-09', '2025-09-11') those three whole days
        ptm_files(SRC, end='2025-09')              through 30 September
        ptm_files(SRC, '2025-09-09T04', '2025-09-09T05')   those two whole hours

    Also accepts `datetime.date` and `datetime.datetime` objects.  Files in
    `src_dir` whose names carry no parseable stamp are left out rather than
    raising, so a stray file alongside the data cannot stop a run."""
    lo = _span(start)[0] if start is not None else None
    hi = _span(end)[1] if end is not None else None

    keep = []
    for path in Path(src_dir).glob(pattern):
        try:
            stamp = file_stamp(path)
        except ValueError:
            continue
        if (lo is None or stamp >= lo) and (hi is None or stamp < hi):
            keep.append(path)
    return sorted(keep)                  # fixed-width stamps: lexical == chronological


# ---------------------------------------------------------------------------
# Shared: quantities and operators the stages are built from
# ---------------------------------------------------------------------------

def missing_mask(cube):
    """Pixels the mosaic does not cover: every plane of `cube` bit-exactly zero.

    Plane-agnostic on purpose, so it reads a 3-plane PTM and a 2-plane PTM-a the
    same way (see the module docstring on missing data)."""
    out = cube[0] == 0
    for plane in cube[1:]:
        out &= plane == 0
    return out


def degree_pb(pB, pBp):
    """Polarized-brightness magnitude sqrt(pB**2 + pB'**2), written degree-pB.

    The same combination renderpunch's `plane='opB'` selector renders, so a
    PTM-a plane 1 and an on-the-fly degree-pB render of the parent PTM agree up
    to the filtering a stage applies."""
    out = pB * pB
    out += pBp * pBp
    return np.sqrt(out, out=out)      # in place: the cube is 67 MB a plane


def block_rank(a, factor: int = 2, rank: int = 1):
    """Decimate `a` by `factor` keeping the `rank`-th smallest valid value of each
    factor x factor block (rank 0 = minimum, 1 = second smallest, ...).

    NaN-aware in the same spirit as renderpunch's `_combine_rank`: missing
    samples are pushed to the high end of the sort and left out of the count, so
    `rank` indexes the valid samples only.  A block holding fewer than
    `rank + 1` valid samples falls back to its largest valid sample rather than
    reaching past the end, and a block with none at all comes back NaN."""
    h, w = a.shape
    if factor == 1:
        return a
    if h % factor or w % factor:
        raise ValueError(f"shape {a.shape} is not divisible by factor {factor}")
    # [i, dy, j, dx] -> [dy, dx, i, j] -> (factor**2, h//factor, w//factor):
    # one sample axis holding every pixel of each block.
    s = (a.reshape(h // factor, factor, w // factor, factor)
          .transpose(1, 3, 0, 2)
          .reshape(factor * factor, h // factor, w // factor))
    valid = np.isfinite(s)
    k = valid.sum(axis=0)
    ordered = np.sort(np.where(valid, s, np.inf), axis=0)
    idx = np.minimum(rank, np.maximum(k - 1, 0)).astype(np.intp)
    out = np.take_along_axis(ordered, idx[np.newaxis], axis=0)[0]
    return np.where(k > 0, out, np.nan)


def temporal_rank(stack, n: int):
    """The `n`-th smallest value of each pixel down axis 0 of `stack`, 0-based.

    `stack` is (m, H, W) -- m frames of one plane -- and the result is (H, W).
    Missing samples sort to the TOP, so they are the largest things in the
    window and can only be selected once the valid samples run out: with fewer
    than `n + 1` valid frames the pick lands on one, and that pixel comes back
    NaN.

    That is deliberately stricter than `block_rank`, which clamps to the largest
    valid sample instead.  The two face different situations: a 2 x 2 quad at the
    ragged coverage edge routinely holds 1-3 valid pixels and clamping is what
    keeps the edge, whereas a temporal window short of `n + 1` valid frames has
    no n-th smallest to report and saying so is more honest than reporting a
    different order statistic under the same name.

    `np.partition` rather than a full sort: only one index is wanted, and
    partition puts exactly that element in its final position for O(m) work per
    pixel instead of O(m log m)."""
    filled = np.where(np.isfinite(stack), stack, np.inf)
    picked = np.partition(filled, n, axis=0)[n]
    return np.where(np.isfinite(picked), picked, np.nan)


def centered_windows(files, m: int, max_dt=None):
    """Pair each file with the symmetric window of `m` files centered on it.

    Returns a list of (center, window) tuples in the order of `files`, where
    `window` is a list of up to `m` paths including the center.  `m` must be odd
    so that a center exists; an even window has no middle frame to attribute the
    output to.

    At the ends of the sequence the window is TRUNCATED rather than shifted, so
    it stays symmetric about its center and the first and last few outputs are
    built from fewer frames.  Shifting instead would keep the count up by
    quietly biasing those outputs in time.

    `max_dt` optionally drops window members further than that from the center,
    as a `datetime.timedelta` or a number of minutes.  The sequence has real
    gaps -- v0m stops on 23 October and resumes in November -- and a window
    chosen purely by file position straddles one, mixing frames days apart as if
    they were minutes apart.  The default of None leaves the window purely
    positional; set it to a few multiples of the nominal cadence to make the
    windows gap-aware, at the cost of shorter windows (and so more NaN) around
    each gap."""
    if m % 2 == 0:
        raise ValueError(f"window must be odd so it has a center; got m={m}")
    files = list(files)
    half = m // 2
    if max_dt is not None and not isinstance(max_dt, _dt.timedelta):
        max_dt = _dt.timedelta(minutes=float(max_dt))
    stamps = [file_stamp(f) for f in files] if max_dt is not None else None

    out = []
    for i, center in enumerate(files):
        lo, hi = max(0, i - half), min(len(files), i + half + 1)
        window = files[lo:hi]
        if max_dt is not None:
            window = [f for f, t in zip(window, stamps[lo:hi])
                      if abs(t - stamps[i]) <= max_dt]
        out.append((center, window))
    return out

def temporal_percentile(stack, q: float):
    """The `q`-th percentile of each pixel down axis 0 of `stack`, as a
    nearest-rank order statistic over the valid frames of that pixel.

    `stack` is (m, H, W) -- m frames of one plane -- and the result is (H, W).
    A pixel's rank is `rint(q/100 * (k - 1))` over the `k` frames in which it is
    valid, not over all `m`, so a pixel covered by 30 frames and one covered by
    180 are each answered at the same fraction of their own sample.  That is
    what keeps the result comparable across the ragged coverage edge, and it is
    the same choice `block_rank` makes in counting only the valid pixels of a
    quad.  A pixel valid in no frame at all comes back NaN.

    Nearest rank rather than interpolating between the two straddling samples,
    so every output pixel is a value some frame actually measured -- the
    convention stages a and b already use, and what
    `np.percentile(..., method='nearest')` computes.  Over a window ~180 frames
    deep the two differ by far less than the noise.

    `stack` is CONSUMED: it is reordered in place, because a window this long
    runs to gigabytes and a second copy of it is the difference between fitting
    in memory and not.  Callers must not reuse it afterwards.

    Only the `rank_max + 1` smallest values of a pixel can ever be selected --
    rank rises with `k`, and `k <= m` -- so one O(m) partition at that depth plus
    a sort of the few rows below it give the exact answer without sorting the
    whole window.  At a 24 h window and the 5th percentile that is 10 rows of
    180."""
    m = stack.shape[0]
    valid = np.isfinite(stack)
    k = valid.sum(axis=0)
    np.logical_not(valid, out=valid)              # reuse the buffer: now "missing"
    np.copyto(stack, np.inf, where=valid)         # missing sorts to the top
    del valid

    rank_max = int(np.rint(q / 100.0 * (m - 1)))
    stack.partition(rank_max, axis=0)             # in place; row rank_max lands home
    low = stack[:rank_max + 1]                    # the rank_max+1 smallest, unordered
    low.sort(axis=0)

    idx = np.rint(q / 100.0 * np.maximum(k - 1, 0)).astype(np.intp)
    picked = np.take_along_axis(low, idx[np.newaxis], axis=0)[0]
    return np.where(k > 0, picked, np.nan)


_EPOCH = _dt.datetime(1970, 1, 1)    # the fixed instant time_windows' grid counts from


def _as_hours(v):
    """`v` as a timedelta, reading a bare number as a count of hours."""
    return v if isinstance(v, _dt.timedelta) else _dt.timedelta(hours=float(v))


def time_windows(files, window, step=None, min_frames: int = 1, epoch=_EPOCH):
    """Place output times on a fixed cadence and pair each with the files lying
    inside a time window centered on it.

    Returns a list of (center, members) tuples -- the same shape
    `centered_windows` returns, so a stage driver maps over either -- where
    `members` are the files within `window` of the center and `center` is one of
    them.  `window` and `step` are in hours (a `datetime.timedelta` also works),
    and `step` defaults to a quarter of the window, so consecutive outputs share
    three quarters of their input.

    Unlike `centered_windows` this selects by TIME, not by file position.  Over a
    window of hours there are far too many frames to assume a cadence across,
    and the v0m sequence has real gaps -- it stops on 23 October and resumes in
    November.  A time window needs no `max_dt` guard for those: a gap simply
    leaves fewer members, and `min_frames` drops a center whose window has gone
    too thin to mean anything.

    The output cadence is coarser than the input, so most files are the center of
    no output.  The centers are placed on a grid of `step` counted from `epoch`
    -- a fixed instant, not the first file -- and each grid time is snapped to
    the nearest file, which becomes the output's name, WCS and DATE-OBS.
    Anchoring to a fixed instant is what makes the output set reproducible:
    extending the date range later ADDS outputs rather than re-timing every one
    that exists, and with a step that divides the day the centers land on round
    UTC hours (a 24 h window steps 6 h, so 00/06/12/18).

    Windows are truncated at the ends of the sequence rather than shifted, as in
    `centered_windows`, so the first and last outputs are built from fewer
    frames.  Two grid times in a sparse stretch can snap to the same file; the
    later one is dropped rather than writing the same output twice."""
    files = list(files)
    if not files:
        return []
    window = _as_hours(window)
    step = _as_hours(step) if step is not None else window / 4
    if step <= _dt.timedelta(0):
        raise ValueError(f"step must be positive; got {step}")

    stamps, files = zip(*sorted((file_stamp(f), Path(f)) for f in files))
    stamps, files = list(stamps), list(files)
    half = window / 2

    out, seen = [], set()
    k0 = int(np.ceil((stamps[0] - epoch) / step))
    k1 = int(np.floor((stamps[-1] - epoch) / step))
    for n in range(k0, k1 + 1):
        t = epoch + n * step
        j = bisect.bisect_left(stamps, t)                  # nearest file to the grid time
        i = min((c for c in (j - 1, j) if 0 <= c < len(stamps)),
                key=lambda c: abs(stamps[c] - t))
        if i in seen:
            continue
        seen.add(i)
        lo = bisect.bisect_left(stamps, stamps[i] - half)   # [c - half, c + half):
        hi = bisect.bisect_left(stamps, stamps[i] + half)   # half-open, no double edge
        members = files[lo:hi]
        if len(members) >= min_frames:
            out.append((files[i], members))
    return out


def interpolation_brackets(files, refs):
    """Pair each file with the reference frames that bracket it in time, and the
    weights of a linear interpolation between them.

    Returns a list of (path, [(ref, weight), ...]) in the order of `files`, where
    the weights sum to 1.  `refs` is a coarser sequence -- a later stage's
    output, say, at a fraction of the input cadence -- and the two sequences need
    share nothing but a clock.

    A file BETWEEN two references gets both, weighted by where it falls:
    `w = (t - t0) / (t1 - t0)` on the later one.  A file outside the reference
    range entirely gets the single nearest reference at weight 1, which is the
    honest thing to do at the ends -- extrapolating a background off the end of
    the sequence would invent structure from the slope of the last two frames.
    A file landing exactly on a reference gets that one alone, since the other's
    weight comes out zero and a zero-weighted frame is not worth reading.

    So the result has one or two entries, never none, and a consumer can loop
    over it without a case for either."""
    files = list(files)
    refs = list(refs)
    if not refs:
        raise ValueError('no reference frames to interpolate between')

    rt, refs = zip(*sorted((file_stamp(r), Path(r)) for r in refs))
    rt, refs = list(rt), list(refs)

    out = []
    for f in files:
        t = file_stamp(f)
        j = bisect.bisect_left(rt, t)
        if j == 0:                                  # before the first reference
            pairs = [(refs[0], 1.0)]
        elif j == len(rt):                          # after the last
            pairs = [(refs[-1], 1.0)]
        else:
            w = (t - rt[j - 1]) / (rt[j] - rt[j - 1])
            pairs = [(refs[j - 1], 1.0 - w), (refs[j], w)]
            pairs = [(r, wt) for r, wt in pairs if wt > 0.0]
        out.append((Path(f), pairs))
    return out


def star_mask(planes, nsigma: float = 15.0, radius: int = 5, size: int = 5):
    """Pixels within `radius` of a compact source more than `nsigma` above its
    own surroundings, in any of `planes`.

    Returns a boolean mask the shape of one plane.  Residual starlight is what
    this is for.  These mosaics arrive starfield-subtracted, but the subtraction
    is imperfect and what it leaves is both bright and temporally violent:
    measured on a v0m frame, a star core runs +28.8 sigma over the local level
    at its centre, +10.0 one pixel out and +2.2 at two, reaching the field
    baseline by five.  Hence a default radius of 5, which covers the footprint
    of the residual rather than its core alone, at a cost near 0.5% of the valid
    pixels.

    The point of masking, rather than trusting the stages to filter it out, is
    that every statistic in this module is minimum-seeking.  They were chosen to
    reject BRIGHT outliers and have no defence against dark ones, so anything a
    star does to the low end of its neighbourhood -- measurably, it inflates the
    spread along its track by 19x -- gets SELECTED by the 20th-percentile
    filter, carried by every later rank filter, and finally stamped along the
    star's 24 h track by PTM-c's 5th percentile as a dark streak.  Marking the
    pixels missing stops that at the source: `_percentile_filter_nan` drops them
    from every neighbourhood, `block_rank` and the temporal filters leave them
    out of their counts, and they travel as missing into b, c and d.

    The background is a `size` x `size` median and the scale is the global
    standard deviation of the residual against it.  Both were chosen by
    measurement: a 5 x 5 median at 15 sigma catches 229 of the 230 cores a 9 x 9
    median finds, masks 0.53% of the valid frame against the 9 x 9\'s 0.46%, and
    costs 2.1 s a plane instead of 5.5.  A local scatter from coarse tiles was
    tried first and is much worse -- bilinear tiles cannot follow the coronal
    gradient near the Sun, so it flagged 10% of the frame while finding barely
    half the stars.

    The union across planes, not a per-plane mask: a star contaminates tB and
    degree-pB alike, and every stage reads missing data as a property of the
    pixel rather than of the plane (see `missing_mask`), so the two must agree."""
    if radius is None or radius < 1:
        return np.zeros(planes[0].shape, bool)

    hit = np.zeros(planes[0].shape, bool)
    for p in planes:
        # nan_to_num for the filter only: ndimage has no NaN-aware median, and
        # the zero-filled coverage gap biases the background low just inside the
        # edge.  Measured, that costs a few hundredths of a percent of extra
        # mask, which is cheaper than a NaN-aware 5 x 5 over a 4096 frame.
        resid = p - ndimage.median_filter(np.nan_to_num(p), size)
        sd = np.nanstd(resid)
        if np.isfinite(sd) and sd > 0:
            hit |= np.isfinite(p) & (resid > nsigma * sd)

    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return ndimage.binary_dilation(hit, yy * yy + xx * xx <= r * r)


# ---------------------------------------------------------------------------
# Shared: headers and the FITS write
# ---------------------------------------------------------------------------

COMPRESS = True         # tile-compress the output HDU (see the notebook for sizes)
QUANTIZE = 32           # RICE quantize_level; ~5 significant digits, well inside the noise

# Structural keywords astropy must set for itself from the new array, and the
# checksums of the array being replaced.  Everything else in the source header
# is carried through so each stage's output stays self-describing.
_DROP = ('SIMPLE', 'BITPIX', 'EXTEND', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3',
         'CHECKSUM', 'DATASUM')


def rescale_header(src_header, shape):
    """Copy a source header and rescale its geometry to describe the cube `shape`.

    Any stage that changes the grid size needs this; a stage that does not can
    call it anyway, since a factor of 1 leaves every value alone.  What it does
    not touch is the stage's own description of its planes -- OBSLAYRn, OBS-MODE,
    HISTORY -- which each stage adds for itself.

    The celestial ('A') WCS is rescaled alongside the helioprojective one: both
    carry CDELT/CRPIX for the two spatial axes, and the render path's
    constellation and planet overlays read the 'A' system, so scaling only the
    primary one would leave the sky overlays half a field out.

    The CTRXWFIn/CTRYWFIn centroids are rescaled too.  They are 0-based pixel
    coordinates on the array, and renderpunch recovers the grid factor as
    NAXIS2 / data height -- which is 1.0 once the output's NAXIS2 matches its own
    data, so the centroids have to be on that grid already or the WFI masking and
    labelling would land at twice their proper radius."""
    hdr = src_header.copy()
    for k in _DROP:
        hdr.remove(k, ignore_missing=True)

    h = shape[-2]
    factor = float(src_header['NAXIS2']) / h       # 4096 -> out_size, usually 2

    for k in ('CDELT1', 'CDELT2', 'CDELT1A', 'CDELT2A'):   # bigger pixels, more sky each
        if k in hdr:
            hdr[k] = hdr[k] * factor
    for k in ('CRPIX1', 'CRPIX2', 'CRPIX1A', 'CRPIX2A'):   # 1-based FITS convention
        if k in hdr:
            hdr[k] = (hdr[k] - 0.5) / factor + 0.5
    for i in (1, 2, 3):                                    # 0-based pixel centroids
        for k in (f'CTRXWFI{i}', f'CTRYWFI{i}'):
            if k in hdr and hdr[k] > 0:                    # -1 is the "sat it out" sentinel
                hdr[k] = (hdr[k] + 0.5) / factor - 0.5
    return hdr, factor


def write_cube(cube, header, dest, compress: bool = COMPRESS,
               quantize: int = QUANTIZE):
    """Write one stage's cube to `dest`, in the 1 = image-HDU layout PTM uses.

    The write goes to a temporary `.part` name and is renamed into place, so an
    interrupted run leaves no truncated file for the next pass to mistake for
    finished work."""
    dest = Path(dest)
    if compress:
        hdu = fits.CompImageHDU(cube, header=header, name='PRIMARY DATA ARRAY',
                                compression_type='RICE_1',
                                quantize_level=quantize)
    else:
        hdu = fits.ImageHDU(cube, header=header, name='PRIMARY DATA ARRAY')
    tmp = dest.with_suffix('.fits.part')
    dest.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp, overwrite=True)
    tmp.replace(dest)


def run_stage(frame_fn, src_path, dest_dir, compress: bool = COMPRESS,
              quantize: int = QUANTIZE, overwrite: bool = False, **kw):
    """The outer shell every stage's one-file driver wants, written once.

    Skip what is already there, build the frame with `frame_fn(path, **kw)`,
    write it atomically, and turn an exception into a counted status rather than
    a raise: returns 'skipped', 'written', or 'FAILED <name>: <error>', so the
    batch loop counts outcomes and one unreadable frame in 13k does not take the
    run down with it.

    A stage wraps this in a module-level `def` of its own -- see `write_ptma`.
    That matters for more than readability: the batch loop hands its driver to a
    process pool, which under spawn pickles the callable by qualified name, so a
    closure built here and bound to a module attribute would not survive the
    trip.  A plain `def` does, and it carries the stage's real signature."""
    src_path, dest_dir = Path(src_path), Path(dest_dir)
    dest = dest_dir / src_path.name
    if dest.exists() and not overwrite:
        return 'skipped'
    try:
        cube, hdr = frame_fn(src_path, **kw)
        write_cube(cube, hdr, dest, compress, quantize)
        return 'written'
    except Exception as exc:                            # noqa: BLE001
        return f'FAILED {src_path.name}: {exc}'


# ---------------------------------------------------------------------------
# Stage a -- PTM-a: a filtered (tB, degree-pB) pair
# ---------------------------------------------------------------------------

PTMA_PCT = (5, 20.0)    # (window size [px], percentile) for step 1
PTMA_RANK = 1           # order statistic within each block for step 2 (1 = 2nd smallest)
PTMA_OUT_SIZE = 2048    # square output size [px]; 4096 // OUT_SIZE sets the block
PTMA_STAR = (15.0, 5)   # (sigma, radius [px]) for star_mask; radius 0 or None is off


def _ptma_header(src_header, shape, pct, rank, star, n_star, nan_fill):
    """The PTM-a header for a cube of `shape`: the rescaled source geometry, plus
    PTM-a's own description of its two planes and how they were made."""
    hdr, factor = rescale_header(src_header, shape)
    h, w = shape[-2:]

    hdr['OBS-MODE'] = 'Polar_tBopB'
    hdr['OBSLAYR1'] = 'Polar_tB'
    hdr['OBSLAYR2'] = 'Polar_opB'
    hdr.remove('OBSLAYR3', ignore_missing=True)
    hdr['DESCRPTN'] = 'PUNCH Level-3 polarized mosaic, filtered (tB, degree-pB) pair'

    size, q = pct
    hdr['PTMASTRN'] = (int(n_star), 'pixels masked as residual starlight')
    hdr.add_history('PTM-a: plane 1 replaced by degree-pB = sqrt(pB**2 + pBp**2)')
    if star is not None and star[1]:
        hdr.add_history(f'PTM-a: masked within {star[1]} px of sources over '
                        f'{star[0]:g} sigma above the local level, both planes, '
                        f'{n_star} px')
    hdr.add_history(f'PTM-a: {size}x{size} spatial percentile filter at the '
                    f'{q:g}th percentile, missing pixels excluded')
    hdr.add_history(f'PTM-a: decimated {int(factor)}x keeping rank-{rank} '
                    f'(0-based) smallest valid value of each block')
    hdr.add_history(f'PTM-a: missing pixels written as '
                    f'{"NaN" if nan_fill else "0"}; WCS and CTRXWFIn/CTRYWFIn '
                    f'rescaled to the {w}x{h} grid')
    return hdr


def ptma_frame(path, pct=PTMA_PCT, rank: int = PTMA_RANK,
               out_size: int = PTMA_OUT_SIZE, star=PTMA_STAR,
               nan_fill: bool = False):
    """Read one PTM file and return (cube, header) for its PTM-a reduction.

    `cube` is a (2, out_size, out_size) float32 array of (tB, degree-pB)."""
    with fits.open(path) as hdul:
        src = hdul[1].header
        # asarray, not astype: the decompressed cube is already float32, and an
        # unconditional astype would copy 200 MB a frame for nothing.
        tB, pB, pBp = np.asarray(hdul[1].data, dtype=np.float32)

    missing = missing_mask((tB, pB, pBp))              # mosaic coverage footprint
    planes = [tB.copy(), degree_pb(pB, pBp)]
    for p in planes:
        p[missing] = np.nan

    # Residual starlight goes BEFORE the filtering, not after: the 20th-percentile
    # filter would otherwise spread a star's neighbourhood over 5 x 5, and every
    # later stage is a minimum-seeking statistic that would carry it.  See
    # `star_mask`.
    n_star = 0
    if star is not None:
        sm = star_mask(planes, star[0], star[1])
        n_star = int(sm.sum())
        for p in planes:
            p[sm] = np.nan

    size, q = pct
    factor = src['NAXIS2'] // out_size
    out = []
    for p in planes:
        if size > 1:
            p = _percentile_filter_nan(p, size, q)      # step 1
        out.append(block_rank(p, factor, rank))         # step 2
    cube = np.stack(out)
    if not nan_fill:
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    cube = cube.astype(np.float32)
    return cube, _ptma_header(src, cube.shape, pct, rank, star, n_star,
                              nan_fill)


def write_ptma(src_path, dest_dir, pct=PTMA_PCT, rank: int = PTMA_RANK,
               out_size: int = PTMA_OUT_SIZE, star=PTMA_STAR,
               nan_fill: bool = False, compress: bool = COMPRESS,
               quantize: int = QUANTIZE, overwrite: bool = False):
    """Convert one PTM file into `dest_dir` as PTM-a, keeping its filename.

    Returns 'skipped', 'written', or 'FAILED <name>: <error>' -- see
    `run_stage`, which this is the stage-a face of."""
    return run_stage(ptma_frame, src_path, dest_dir, compress, quantize,
                     overwrite, pct=pct, rank=rank, out_size=out_size,
                     star=star, nan_fill=nan_fill)


# ---------------------------------------------------------------------------
# Stage b -- PTM-b: PTM-a put through a pixelwise temporal rank filter
# ---------------------------------------------------------------------------
#
# For each PTM-a frame, take the symmetric window of PTMB_M frames centered on
# it, sort each pixel's PTMB_M values with the undefined ones at the top, and
# keep the PTMB_N-th smallest.  Planes, grid and WCS are untouched -- the filter
# runs pixelwise down the time axis, independently for tB and degree-pB -- so a
# PTM-b file is shaped exactly like its PTM-a parent.
#
# This is the symmetric counterpart of what the render path does.  renderpunch's
# 'persistent-rank' is a CENTERED rank filter -- the same shape of operation as
# this one -- followed by a causal z-filter, s[i] = (1-kappa)*s[i-1] + kappa*r[i],
# which carries state forward in time and holds the last good value across
# coverage gaps.  That trailing stage is what makes the mode asymmetric as a
# whole; PTM-b stops at the centered rank filter, so nothing propagates and a
# feature is not smeared along its own past.  (renderpunch's plain 'rank' mode is
# the centered filter alone, the closest render-time equivalent of what PTM-b
# bakes in.)  The cost either way is that PTM-b cannot be produced in a single
# forward pass of a live stream -- it needs the frames on both sides, which is no
# obstacle for a reduction over an archive.
#
# Stage b reads PTM-a, not PTM, and that is a deliberate ordering: the temporal
# window needs PTMB_M frames per output, so it multiplies the read.  Against PTM
# that would be PTMB_M x 54 MB of compressed 4096-square cubes per output frame,
# on top of an I/O cost that is already the binding constraint for stage a.
# Against PTM-a it is PTMB_M x 5 MB, and a 7-frame window is ~235 MB resident.

PTMB_M = 7              # frames in the symmetric window; must be odd
PTMB_N = 1              # 0-based order statistic in the window (1 = 2nd smallest),
                        # the same convention as PTMA_RANK and renderpunch's m_rank
PTMB_MAX_DT = None      # None: windows are purely positional; see centered_windows


def _ptmb_header(center_header, shape, n, m_used, date_beg, date_end, nan_fill):
    """The PTM-b header for a cube of `shape`: the center frame's own header --
    PTM-a's plane description and HISTORY included, so the provenance chain stays
    intact -- with the window's extent and this stage's filter recorded.

    DATE-OBS and DATE-AVG stay the center frame's, since that is the time the
    output is attributed to, while DATE-BEG and DATE-END widen to span the whole
    window, which is the interval the pixel values were actually drawn from."""
    hdr, _ = rescale_header(center_header, shape)      # factor 1: geometry unchanged

    hdr['DESCRPTN'] = ('PUNCH Level-3 polarized mosaic, (tB, degree-pB) pair, '
                       'temporally rank-filtered')
    if date_beg:
        hdr['DATE-BEG'] = date_beg
    if date_end:
        hdr['DATE-END'] = date_end

    hdr.add_history(f'PTM-b: pixelwise temporal rank filter, kept the rank-{n} '
                    f'(0-based) smallest of a symmetric {m_used}-frame window')
    hdr.add_history('PTM-b: window centered on this frame, undefined values '
                    'sorted to the top; a pixel with fewer than '
                    f'{n + 1} valid frames is left undefined')
    hdr.add_history(f'PTM-b: undefined pixels written as '
                    f'{"NaN" if nan_fill else "0"}; DATE-BEG/DATE-END span the '
                    f'window, DATE-OBS is the center frame')
    return hdr


def ptmb_frame(path, window, n: int = PTMB_N, nan_fill: bool = False):
    """Read a window of PTM-a files and return (cube, header) for the PTM-b frame
    centered on `path`.

    `window` is the list of paths to combine, as `centered_windows` builds it,
    and must contain `path`.  The result is shaped like one PTM-a cube; every
    plane is filtered independently down the time axis.

    Each frame's missing pixels are lifted to NaN before the sort.  That step is
    not optional: PTM-a writes missing as an exact 0, and 0 is a perfectly
    ordinary-looking small number to a rank filter -- left as data it would be
    picked as the smallest value across most of the window and black out the
    field."""
    window = [Path(p) for p in window]
    path = Path(path)
    if path not in window:
        raise ValueError(f"{path.name} is not in its own window")

    stack = None
    center_header, date_beg, date_end = None, None, None
    for i, p in enumerate(window):
        with fits.open(p) as hdul:
            hdr = hdul[1].header
            cube = np.array(hdul[1].data, dtype=np.float32)     # own copy: edited below
            if p == path:
                center_header = hdr.copy()
            beg, end = hdr.get('DATE-BEG'), hdr.get('DATE-END')
        if beg:                                   # ISO strings compare lexically
            date_beg = beg if date_beg is None else min(date_beg, beg)
        if end:
            date_end = end if date_end is None else max(date_end, end)

        missing = missing_mask(cube)
        cube[:, missing] = np.nan
        if stack is None:
            stack = np.empty((cube.shape[0], len(window)) + cube.shape[1:],
                             np.float32)
        stack[:, i] = cube

    out = np.stack([temporal_rank(stack[z], n) for z in range(stack.shape[0])])
    if not nan_fill:
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out = out.astype(np.float32)
    return out, _ptmb_header(center_header, out.shape, n, len(window),
                             date_beg, date_end, nan_fill)


def write_ptmb(item, dest_dir, n: int = PTMB_N, nan_fill: bool = False,
               compress: bool = COMPRESS, quantize: int = QUANTIZE,
               overwrite: bool = False):
    """Convert one (center, window) pair from `centered_windows` into `dest_dir`
    as PTM-b, keeping the center frame's filename.

    Takes the pair as a single argument so it maps straight over the list
    `centered_windows` returns.  Returns 'skipped', 'written', or
    'FAILED <name>: <error>' -- see `run_stage`, which this is the stage-b face
    of."""
    center, window = item
    return run_stage(ptmb_frame, center, dest_dir, compress, quantize,
                     overwrite, window=window, n=n, nan_fill=nan_fill)


# ---------------------------------------------------------------------------
# Stage c -- PTM-c: PTM-b reduced to a low percentile over a long baseline
# ---------------------------------------------------------------------------
#
# Stage b's window is a handful of frames and leaves PTM-b on PTM-a's cadence;
# stage c is the long-baseline version of the same idea.  Each output takes every
# PTM-b frame within PTMC_WINDOW hours of its own time and keeps the PTMC_PCT'th
# percentile of each pixel, over the valid frames of that pixel only.  Outputs
# step at a quarter of the window, so consecutive PTM-c frames share three
# quarters of their input: the series moves smoothly in time without being the
# product of any running filter, and each frame stands on its own.
#
# Three things differ from stage b besides the scale, all of them in
# `time_windows` rather than here:
#
#   * The window is chosen by TIME, not by file position.  At 24 h it spans ~180
#     frames, far too wide to assume a cadence across, and a gap in the sequence
#     just leaves fewer members -- recorded in PTMCFRMS -- instead of silently
#     reaching days either side the way a positional window would.
#   * The output cadence is coarser than the input, so most PTM-b frames center
#     no output at all.  One PTM-c per PTMC_WINDOW/4 of elapsed time is one per
#     45 PTM-b frames at the nominal 8-minute cadence.
#   * The centers sit on a grid anchored to a fixed instant and each is snapped
#     to the nearest PTM-b frame, so widening the date range later adds outputs
#     instead of re-timing the ones already written.
#
# MEMORY is the binding constraint here, not I/O.  One output holds its whole
# window resident: at 24 h that is ~180 frames x 2 planes x 2048**2 float32 =
# 6.0 GB, which is why the batch runs 2 workers where stages a and b run 8.  It
# scales with the window, so halving the window halves the footprint.
#
# A K x K spatial MEDIAN finishes each frame, after the temporal percentile and
# before the write.  What it is there to remove is the NEGATIVE-GOING SPIKES the
# percentile leaves behind: each pixel is reduced from its own stack, so a pixel
# whose ~180 samples happen to hold a few anomalously low ones selects one of
# them, and the frame comes out peppered with isolated dark pixels that have no
# counterpart in their neighbours.  A median drops an isolated outlier outright,
# where a mean would only spread it across the neighbourhood.  It is the same
# NaN-aware operator stage a uses (renderpunch's `_percentile_filter_nan` at
# q=50), so missing pixels stay out of every neighbourhood and the valid
# footprint is preserved.
#
# Stage c reads PTM-b rather than PTM-a on purpose.  The low percentile over a
# long baseline is already a floor-finding statistic, and feeding it frames that
# have been through stage b's short rank filter costs nothing and removes the
# per-frame outliers before they are ever sorted against each other.

PTMC_WINDOW = 24.0      # window length [hours], centered on the output time
PTMC_PCT = 5.0          # percentile of each pixel kept, over its valid frames only
PTMC_STEP = None        # output cadence [hours]; None means PTMC_WINDOW / 4
PTMC_MIN_FRAMES = 1     # drop a center whose window holds fewer frames than this
PTMC_MEDIAN = 7         # K of the K x K spatial median run over the output; 0 or 1 is off


def _ptmc_header(center_header, shape, q, window, m_used, date_beg, date_end,
                 median, nan_fill):
    """The PTM-c header for a cube of `shape`: the center frame's own header --
    PTM-b's plane description and the whole HISTORY chain included -- with this
    stage's window and statistic recorded.

    DATE-OBS and DATE-AVG stay the center frame's, since that is the time the
    output is attributed to, while DATE-BEG and DATE-END widen to span the
    window, which is the interval the pixel values were drawn from.  The window
    is long enough that the gap between them matters: a PTM-c frame is labelled
    with one instant but built from a day."""
    hdr, _ = rescale_header(center_header, shape)      # factor 1: geometry unchanged

    hdr['DESCRPTN'] = ('PUNCH Level-3 polarized mosaic, (tB, degree-pB) pair, '
                       'long-baseline percentile')
    if date_beg:
        hdr['DATE-BEG'] = date_beg
    if date_end:
        hdr['DATE-END'] = date_end

    hours = _as_hours(window).total_seconds() / 3600.0
    hdr['PTMCWNDW'] = (hours, '[h] PTM-c window length')
    hdr['PTMCPCT'] = (q, '[percent] PTM-c percentile kept per pixel')
    hdr['PTMCFRMS'] = (m_used, 'PTM-c frames combined')

    hdr.add_history(f'PTM-c: pixelwise temporal {q:g}th percentile over a '
                    f'{hours:g} h window centered on this frame')
    hdr.add_history(f'PTM-c: {m_used} PTM-b frames in the window; a nearest-rank '
                    f'percentile over the valid frames of each pixel, so a pixel '
                    f'valid in none is left undefined')
    if median > 1:
        hdr.add_history(f'PTM-c: {median}x{median} spatial median over the result, '
                        f'missing pixels excluded')
    hdr.add_history(f'PTM-c: undefined pixels written as '
                    f'{"NaN" if nan_fill else "0"}; DATE-BEG/DATE-END span the '
                    f'window, DATE-OBS is the center frame')
    return hdr


def ptmc_frame(path, window, q: float = PTMC_PCT, window_hours=PTMC_WINDOW,
               median: int = PTMC_MEDIAN, nan_fill: bool = False):
    """Read a window of PTM-b files and return (cube, header) for the PTM-c frame
    centered on `path`.

    `window` is the list of paths to combine, as `time_windows` builds it, and
    must contain `path`.  The result is shaped exactly like one PTM-b cube; each
    plane is reduced independently down the time axis.

    `window_hours` is recorded in the header and used for nothing else -- what
    was actually combined is in DATE-BEG/DATE-END and PTMCFRMS -- so pass the
    same window `time_windows` was given.

    Each frame's missing pixels are lifted to NaN before the sort, as in stage b
    and for the same reason: PTM-b writes missing as an exact 0, and a 0 left as
    data is an ordinary-looking small number to an order statistic, so it would
    be picked as the low percentile across most of the field.

    `median` is K of a K x K spatial median run over the finished frame, after
    the temporal percentile, and it is there to remove the negative-going spikes
    the percentile leaves: each pixel is reduced from its own stack, so one whose
    samples hold a few anomalously low values selects one and stands out dark
    against neighbours that did not.  0 or 1 turns it off.

    Memory: the whole window is resident, 2 x len(window) x H x W float32, which
    is 6.0 GB for a 24 h window of 2048-square frames.  That is what caps the
    pool size -- see C_WORKERS in the notebook."""
    window = [Path(p) for p in window]
    path = Path(path)
    if path not in window:
        raise ValueError(f"{path.name} is not in its own window")

    stack = None
    center_header, date_beg, date_end = None, None, None
    for i, p in enumerate(window):
        with fits.open(p) as hdul:
            hdr = hdul[1].header
            cube = np.array(hdul[1].data, dtype=np.float32)   # own copy: edited below
            if p == path:
                center_header = hdr.copy()
            beg, end = hdr.get('DATE-BEG'), hdr.get('DATE-END')
        if beg:                                   # ISO strings compare lexically
            date_beg = beg if date_beg is None else min(date_beg, beg)
        if end:
            date_end = end if date_end is None else max(date_end, end)

        missing = missing_mask(cube)
        cube[:, missing] = np.nan
        if stack is None:
            stack = np.empty((cube.shape[0], len(window)) + cube.shape[1:],
                             np.float32)
        stack[:, i] = cube

    # One plane at a time, and temporal_percentile consumes what it is handed:
    # between them that keeps the peak near the stack itself rather than twice it.
    out = np.stack([temporal_percentile(stack[z], q)
                    for z in range(stack.shape[0])])
    del stack
    if median > 1:                            # NaN-aware, as in stage a
        out = np.stack([_percentile_filter_nan(p, median, 50.0) for p in out])
    if not nan_fill:
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out = out.astype(np.float32)
    return out, _ptmc_header(center_header, out.shape, q, window_hours,
                             len(window), date_beg, date_end, median, nan_fill)


def write_ptmc(item, dest_dir, q: float = PTMC_PCT, window_hours=PTMC_WINDOW,
               median: int = PTMC_MEDIAN, nan_fill: bool = False,
               compress: bool = COMPRESS, quantize: int = QUANTIZE,
               overwrite: bool = False):
    """Reduce one (center, window) pair from `time_windows` into `dest_dir` as
    PTM-c, keeping the center frame's filename.

    Takes the pair as a single argument so it maps straight over the list
    `time_windows` returns.  Returns 'skipped', 'written', or
    'FAILED <name>: <error>' -- see `run_stage`, which this is the stage-c face
    of."""
    center, window = item
    return run_stage(ptmc_frame, center, dest_dir, compress, quantize,
                     overwrite, window=window, q=q, window_hours=window_hours,
                     median=median, nan_fill=nan_fill)


# ---------------------------------------------------------------------------
# Stage d -- PTM-d: PTM-b with the interpolated PTM-c background subtracted
# ---------------------------------------------------------------------------
#
# PTM-c is a floor: the 5th percentile of each pixel over a day, which is close
# to whatever is not varying on that timescale.  Stage d takes it back off the
# full-cadence data, so a PTM-d frame is one PTM-b frame minus the slowly-moving
# background underneath it, and what survives is what changed within the day.
#
# One PTM-d per PTM-b, at PTM-b's own cadence, keeping its filename, grid, WCS
# and DATE-BEG/DATE-END -- the frame is PTM-b's, and PTM-c only supplies what is
# taken away from it.
#
# PTM-c is produced once per PTMC_WINDOW/4, so it is far too sparse to subtract
# frame for frame: at a 24 h window one PTM-c covers 45 PTM-b frames, and
# subtracting the nearest one throughout would step the background every 6 hours
# and stamp that step into the series.  So the background is interpolated
# linearly in time between the two PTM-c frames that bracket each PTM-b (see
# `interpolation_brackets`), and outside the PTM-c range -- the first and last
# half-step of the run, ~7% of a week's frames -- the nearest PTM-c is used
# whole rather than extrapolated.
#
# A pixel needs BOTH brackets to be valid, since NaN propagates through the
# weighted sum.  That sounds strict and costs nothing here: PTM-c is a union over
# ~180 frames, so its footprint contains PTM-b's, and measured over the v0m week
# there is no pixel at all that is valid in PTM-b and missing in PTM-c.  The
# footprints of two PTM-c frames differ by 0.19%, all of it outside PTM-b's own
# coverage.
#
# One caveat on the missing-data convention.  PTM-d is a DIFFERENCE, so its real
# values sit near zero, where the convention writes uncovered pixels as an exact
# 0.  `missing_mask` wants every plane bit-exactly zero at once, which two
# independent float32 differences will not be, so the two cannot be confused in
# practice -- but `nan_fill=True` is the honest option if PTM-d is going
# somewhere that would rather read NaN.


def _ptmd_header(src_header, shape, refs, nan_fill):
    """The PTM-d header for a cube of `shape`: the PTM-b frame's own header, with
    the background that was subtracted recorded.

    DATE-BEG, DATE-OBS and DATE-END are left as PTM-b wrote them.  The frame is
    PTM-b's and covers PTM-b's window; PTM-c only supplied what came off it, and
    that provenance belongs in HISTORY rather than in the frame's own times."""
    hdr, _ = rescale_header(src_header, shape)         # factor 1: geometry unchanged

    hdr['DESCRPTN'] = ('PUNCH Level-3 polarized mosaic, (tB, degree-pB) pair, '
                       'PTM-c background subtracted')
    hdr['PTMDNREF'] = (len(refs), 'PTM-c frames in the subtracted background')

    terms = ' + '.join(f'{file_stamp(r):%Y%m%d%H%M%S} w={w:.4f}' for r, w in refs)
    hdr.add_history('PTM-d: subtracted a PTM-c background, interpolated linearly '
                    'in time' if len(refs) > 1 else
                    'PTM-d: subtracted the nearest PTM-c background, this frame '
                    'lying outside the PTM-c range')
    hdr.add_history(f'PTM-d: background = {terms}')
    hdr.add_history(f'PTM-d: undefined pixels written as '
                    f'{"NaN" if nan_fill else "0"}; a pixel needs every '
                    f'contributing frame valid, PTM-b and PTM-c alike')
    return hdr


def ptmd_frame(path, refs, nan_fill: bool = False):
    """Read one PTM-b file and the PTM-c frames bracketing it, and return
    (cube, header) for PTM-b minus the interpolated PTM-c.

    `refs` is the [(path, weight), ...] list `interpolation_brackets` builds --
    two frames weighted by where `path` falls between them, or one at weight 1
    outside the PTM-c range.  The result is shaped exactly like the PTM-b cube.

    Missing pixels are lifted to NaN in every frame before the arithmetic, so a
    pixel that any contributor does not cover comes out undefined rather than
    having an exact 0 subtracted from it -- which, the background being of the
    same order as the data, would leave something that looks like signal."""
    path = Path(path)
    with fits.open(path) as hdul:
        src = hdul[1].header.copy()
        cube = np.array(hdul[1].data, dtype=np.float32)     # own copy: edited below
    cube[:, missing_mask(cube)] = np.nan

    refs = [(Path(r), float(w)) for r, w in refs]
    bg = None
    for ref, w in refs:
        with fits.open(ref) as hdul:
            c = np.array(hdul[1].data, dtype=np.float32)
        c[:, missing_mask(c)] = np.nan
        c *= np.float32(w)
        bg = c if bg is None else bg + c                    # NaN propagates: both needed
    cube -= bg

    if not nan_fill:
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    cube = cube.astype(np.float32)
    return cube, _ptmd_header(src, cube.shape, refs, nan_fill)


def write_ptmd(item, dest_dir, nan_fill: bool = False, compress: bool = COMPRESS,
               quantize: int = QUANTIZE, overwrite: bool = False):
    """Reduce one (path, refs) pair from `interpolation_brackets` into `dest_dir`
    as PTM-d, keeping the PTM-b frame's filename.

    Takes the pair as a single argument so it maps straight over the list
    `interpolation_brackets` returns.  Returns 'skipped', 'written', or
    'FAILED <name>: <error>' -- see `run_stage`, which this is the stage-d face
    of."""
    path, refs = item
    return run_stage(ptmd_frame, path, dest_dir, compress, quantize, overwrite,
                     refs=refs, nan_fill=nan_fill)


# ---------------------------------------------------------------------------
# Export -- PTM-d-export: PTM-d with a third, all-zero plane
# ---------------------------------------------------------------------------
#
# Every stage above carries two planes, (tB, degree-pB), because stage a traded
# PTM's (tB, pB, pBp) triplet for the pB magnitude.  A reader that expects a
# three-plane PTM cube therefore cannot take PTM-d as it stands, so the export
# pads it back to three with a plane of zeros -- same grid, same WCS, same
# filename, one more layer.
#
# The zero plane is a placeholder, not data: it is labeled 'zero' in OBSLAYR3
# rather than being passed off as a Stokes component, and OBS-MODE says so too.
# Anything reading it as a measurement is reading a constant.
#
# RICE handles the padding cleanly -- an all-zero plane quantizes to exact zeros
# on the way back, verified rather than assumed -- and costs ~150 KiB a frame on
# top of PTM-d's 6.4 MiB, which is tile overhead rather than content.


def _ptmd_export_header(src_header, shape):
    """The PTM-d-export header for a cube of `shape`: PTM-d's own header with the
    third plane declared.

    The third axis needs nothing done to it.  CTYPE3/CDELT3/CRPIX3 arrive as
    STOKES/1.0/0.0, which describes an axis of any length, and astropy sets
    NAXIS3 from the array it is handed -- so the plane count is the array's
    business and the WCS is already correct for it.

    DATAZER is the one statistic that moves.  It counts zero-valued pixels, and
    the new plane is nothing but; the DATA* percentiles are all defined over
    non-zero pixels, so a plane of zeros leaves every one of them alone."""
    hdr, _ = rescale_header(src_header, shape)         # factor 1: geometry unchanged

    hdr['OBS-MODE'] = 'Polar_tBopBzero'
    hdr['OBSLAYR3'] = ('zero', 'Image Mode for third datacube layer')
    hdr['DESCRPTN'] = ('PUNCH Level-3 polarized mosaic, (tB, degree-pB, zero) '
                       'triplet, PTM-c background subtracted')
    if 'DATAZER' in hdr:
        hdr['DATAZER'] = int(hdr['DATAZER']) + int(shape[-2]) * int(shape[-1])

    hdr.add_history('PTM-d-export: appended a third all-zero plane, OBSLAYR3 '
                    '= zero, a placeholder for readers wanting three planes')
    return hdr


def ptmd_export_frame(path, planes: int = 3):
    """Read one PTM-d file and return (cube, header) with the cube padded out to
    `planes` planes, the added ones all zero.

    No arithmetic touches the existing planes: they are copied into a zero array
    and handed back, so the cube returned here is identical to the one PTM-d
    holds.  The file written from it is not quite, since `write_cube` quantizes
    again: measured on a real frame, 80% of pixels move by at most 4.1e-17,
    which is 7e-4 of the frame's own DATASIG and the same size as the error the
    first write already introduced.  Re-reading an export is therefore as good as
    re-reading PTM-d, not better.

    What does survive exactly is PTM-d's missing-data convention.  RICE leaves a
    zero a zero, so an uncovered pixel is still an exact 0 in both real planes
    and `missing_mask` picks out the same pixels in the export as in its parent --
    checked over a frame's 804,397 of them, not assumed.

    `planes` is a parameter only so the padding is not hardwired to one layer;
    a cube already that deep comes back untouched."""
    path = Path(path)
    with fits.open(path) as hdul:
        src = hdul[1].header.copy()
        cube = np.asarray(hdul[1].data, dtype=np.float32)

    if cube.shape[0] >= planes:
        out = cube.astype(np.float32, copy=True)
    else:
        out = np.zeros((planes,) + cube.shape[1:], dtype=np.float32)
        out[:cube.shape[0]] = cube

    return out, _ptmd_export_header(src, out.shape)


def write_ptmd_export(src_path, dest_dir, planes: int = 3,
                      compress: bool = COMPRESS, quantize: int = QUANTIZE,
                      overwrite: bool = False):
    """Pad one PTM-d file into `dest_dir` as PTM-d-export, keeping its filename.

    Returns 'skipped', 'written', or 'FAILED <name>: <error>' -- see `run_stage`,
    which this is the export's face of."""
    return run_stage(ptmd_export_frame, src_path, dest_dir, compress, quantize,
                     overwrite, planes=planes)
