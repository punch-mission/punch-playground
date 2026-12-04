#!/usr/bin/env python3
"""
renderpunch.py — Render PUNCH FITS mosaics to annotated JPEGs.

A small rendering toolkit for turning PUNCH mosaic data products into display
JPEGs (and, optionally, downsampled FITS). Everything is collected behind a
single ``RenderPUNCH`` driver that walks a directory of frames, plus the
lower-level helpers it is built from (load_frame, render_frame,
render_sequence, save_fits, …) for callers that need finer control. Every
rendering choice — the photometric stretch (VMIN/VMAX/GAMMA), the missing-data
thresholds, the output size, the persistence-of-vision filter, the Sun disk,
and the annotation slug/stamp — is a keyword argument with a module-level
default.

Works for any PUNCH mosaic product — CTM, PTM, CAM, PAM. The 2-D products (CTM,
CAM) are rendered as-is; the polarized products (PTM, PAM) arrive as a 3-D cube
whose leading axis runs over (B, pB, pB'), and the `plane` argument selects which
2-D plane to render (default 'B') or the derived 'opB' magnitude
sqrt(pB**2 + pB'**2). The `plane='pBtB'` selector is different in kind: instead
of reducing the cube to one image it carries planes 0 and 1 all the way through
and mixes them into color channels at render time — R=tB, B=pB, G=their mean —
so polarized and total brightness are read off one frame at once. Under that
mix, `neg_pb` reddens pixels whose pB has gone negative, which Thomson
scattering cannot produce and which therefore mark pipeline artifacts.

The per-frame pipeline is: read the FITS mosaic and demote missing/out-of-range
pixels to NaN; optionally invalidate one WFI's contribution (``mask_wfi``);
optionally pre-filter each frame with a NaN-aware spatial percentile
(``medfilter``) on the native grid; block-average from the native
grid down to ``out_size`` in linear B-sun units (so the downsample doesn't
distort the photometry); optionally
combine each frame with its neighbours via a persistence-of-vision filter
(exponential, centered rank, or gap-filling persistent rank); optionally rescale
each pixel by a power of its solar elongation; stretch with a gamma-corrected
power law under the PUNCH colormap; overlay a to-scale solar disk and text
annotations; and write the result as a JPEG.

Jupyter usage
-------------
    from pathlib import Path
    from renderpunch import RenderPUNCH

    # Reproduce the notebook's first "render all frames" loop (2-D CTM):
    RenderPUNCH(Path('data/CTM'), Path('data/CTM-jpeg'))

    # Polarized 3-D product (PTM), rendering the pB plane:
    RenderPUNCH(Path('data/PTM'), Path('data/PTM-pB-jpeg'), plane='pB')

    # Both at once, tB and pB mixed into color channels:
    RenderPUNCH(Path('data/PTM'), Path('data/PTM-pBtB-jpeg'), plane='pBtB')

    # Persistent (non-causal centered-rank + gap-filling) render, also dumping
    # the filtered stream as downsampled FITS for a later photometric mix:
    RenderPUNCH(Path('data/CTM'), Path('data/CTM-jpeg-persistent'),
                persist_mode='persistent-rank', n_frames=5, m_rank=1, kappa=0.5,
                name=None, fits_dir=Path('data/CTM-persistent-fits'))

    # Display a single frame inline (a punchbowl NDCube or a FITS path) instead
    # of writing a JPEG -- run %matplotlib inline first (import forces Agg):
    show_frame(cube_or_path, vmin=2e-15, vmax=6e-13, constellations=True)

The lower-level helpers (load_frame, render_frame, render_sequence, save_fits,
show_frame, …) remain importable for callers that need finer control than
RenderPUNCH offers.
"""

import colorsys
import json
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord, get_body
from scipy.ndimage import map_coordinates, zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

from punchbowl.data.visualize import cmap_punch

_FONT_PATH = findfont(FontProperties(family='monospace'))


# --------------------------------------------------------------------------- #
# Default parameters (the notebook's "Parameters" globals).  These are the
# defaults for RenderPUNCH and the helpers below; override per call as needed.
# --------------------------------------------------------------------------- #

VMIN  = 3e-15    # B-sun, lower clip of the color stretch
VMAX  = 6e-13    # B-sun, upper clip of the color stretch
GAMMA = 1 / 2.4  # gamma correction applied for JPEG display (encode with 1/2.2)

# Anything below MIN_VALID (or above MAX_VALID) is treated as missing data rather
# than as a real measurement: uncovered mosaic pixels come through as zeros
# rather than NaN, and this catches them along with noise excursions.  Applied at
# load time, before the block-average, so sub-threshold pixels don't drag down
# the downsampled value -- and so every persistence mode inherits it, since they
# all treat non-finite as missing.
MIN_VALID = VMIN / 10   # B-sun
MAX_VALID = VMAX * 10   # B-sun

OUT_SIZE = 4096         # target square output size [px]
JPEG_QUALITY = 99

# Radial (elongation) scaling: multiply each pixel by (eps/eps0)**EPS_POWER,
# where eps is the pixel's elongation -- its angular distance from the Sun in the
# image plane [deg] -- and EPS0 is the datum elongation at which the weight is 1.
# EPS_POWER = 0 (the default) disables it (every pixel x1); a positive power
# boosts the faint outer corona relative to the bright inner field.
EPS_POWER = 0.0         # exponent on (eps/eps0); 0 disables radial scaling
EPS0      = 10.0        # datum elongation [deg] where the weight is unity

# Which 2-D plane to pull from a 3-D polarized product (PTM/PAM): the leading
# axis runs over (B, pB, pB'), aka pBp.  Besides those three stored planes, the
# derived selector 'opB' (or '°pB') renders the polarized-brightness magnitude
# sqrt(pB**2 + pB'**2).  Ignored for 2-D products (CTM/CAM).
PLANE = 'B'
_PLANES = {'tB': 0, 'B': 0, 'pB': 1, 'pBp': 2, "pB'": 2}

# Multi-plane (color-mixing) selectors.  These are not a choice of 2-D plane at
# all: a frame selected this way travels the whole pipeline as a (nchan, H, W)
# stack and render_frame mixes the channels into RGB itself, rather than
# normalizing one image and handing it to a colormap.  Both of them read planes
# 0 and 1 of a polarized cube: 'pBtB' puts tB and pB in separate channels (see
# _mix_rgb), while 'pratio' takes brightness from tB and color from the ratio
# pB/tB (see _ratio_rgb).  A mix selector needs a polarized product; handed a
# single-plane frame (CTM/CAM) it raises.
_MIX_PLANES = ('pbtb', 'pratio')

# Flag unphysical negative pB under the 'pBtB' mix by reddening those pixels.
# Thomson scattering off coronal electrons polarizes tangentially to the limb,
# so pB is POSITIVE DEFINITE: a negative pB is never signal, it is the pipeline
# showing through -- an oversubtracted background, residual starlight, a level
# offset between contributors.  The mix already darkens those pixels (blue
# clips at zero and green falls to half of red), which reads as "nothing here"
# rather
# than "something is wrong"; this lifts the red channel instead, by
# NEG_PB_GAIN x |pB| in linear B-sun units, so the bad pixels announce
# themselves in red against the ordinary warm-and-blue field.
#
# NEG_PB False (the default) leaves renders alone; True uses NEG_PB_GAIN; a
# number sets the gain directly, the way `medfilter` and `mask_wfi` take either
# a bare value or a fuller spec.  The gain is 3 because |pB| is small next to
# the stretch and 1x barely tints -- it is a visibility knob on a diagnostic,
# not a calibrated quantity, so read the red as "negative here", never as "this
# negative".
NEG_PB = False
NEG_PB_GAIN = 3.0

# The 'pratio' palette.  Brightness is carried by tB alone and color by the
# polarization ratio p = pB/tB alone, so the two are read off independently:
# luminance means brightness, hue means polarization, and neither contaminates
# the other.  The color runs along a straight line between two marker colors,
# warm at p=0 and cool at p=1.
#
# The markers are chosen under three constraints.  Their Rec.601 lumas MATCH
# (0.7919 and 0.7916), which is what holds the apparent brightness steady along
# the whole path -- luma is a linear functional, so a straight interpolation
# between two equal-luma colors has that same luma at every point, and no
# perceptual color space is needed to arrange it.  Neither exceeds saturation
# 0.5, which keeps the Helmholtz-Kohlrausch effect from inflating the apparent
# brightness of the most strongly colored pixels.  And neither is white or near
# it, so white is left to mean one thing only: brightness off the top of the
# scale.
#
# The cool marker's saturation is 0.42 because 0.412 is where its luma crosses
# the warm marker's: below that the warm end binds and extra cool saturation is
# free, above it the cool end binds and the WHOLE IMAGE dims to match (S=0.5
# would cost 5.5%).  Blue carries only 11.4% of Rec.601 luma, which is why the
# cool marker sits at hue 200 rather than a deeper blue -- a blue-dominant
# marker this light would have to be much paler.
# The markers are given as (hue in degrees, saturation) and built at full value,
# because the matched-luma condition is the whole design and should be enforced
# rather than written down: _pratio_markers scales both to the lower of the two
# lumas, so the pair stays matched if you retune a hue or a saturation here.
PRATIO_WARM_HS = (30, 0.50)    # amber, (254,190,127) once matched
PRATIO_COOL_HS = (200, 0.42)   # sky,   (148,219,255) once matched

_REC601 = np.array([0.299, 0.587, 0.114])


def _pratio_markers(warm_hs=PRATIO_WARM_HS, cool_hs=PRATIO_COOL_HS):
    """The two 'pratio' marker colors, scaled to a common Rec.601 luma.

    Each is built at full value from its (hue, saturation), then both are scaled
    to the LOWER of the two lumas -- whichever marker is the darker one binds,
    and the other comes down to meet it. That costs some peak brightness, and it
    is what buys constant luminance along the whole interpolation: luma is a
    linear functional of RGB, so if the endpoints share one, every point between
    them shares it too, with no perceptual color space involved."""
    warm = np.array(colorsys.hsv_to_rgb(warm_hs[0] / 360, warm_hs[1], 1.0))
    cool = np.array(colorsys.hsv_to_rgb(cool_hs[0] / 360, cool_hs[1], 1.0))
    y = min(_REC601 @ warm, _REC601 @ cool)
    return warm * y / (_REC601 @ warm), cool * y / (_REC601 @ cool)


PRATIO_WARM, PRATIO_COOL = _pratio_markers()

# Where the path sits as a function of p.  The color is placed at t = p**K, so
# K > 1 travels more slowly through the warm end and hands more of the range to
# it.  The path turns from warm to cool (R = B) at t = 0.543, so the crossover
# lands at p = 0.543**(1/K): 0.34 at K=0.56, 0.60 at K=1.2, 0.68 at K=1.6.  At
# 1.2 roughly 96% of a mosaic's visible pixels render warm and the cool end is
# left to the streamers.  K is doing perceptual work here, not physical: if you
# ever want the two separated, the form is t = ((p - p0)/(1 - p0))**K with p0
# the ratio you consider unpolarized background.
PRATIO_K = 1.2

# Softens the ratio's denominator: p = pB / (tB + PRATIO_EPS * (vmax - vmin)).
# pB/tB is noisy wherever tB is small, and this keeps a faint pixel's hue from
# being set by the noise.  Those pixels are nearly black anyway, since the
# brightness term mutes them, so the floor only has to stop the ratio running
# away.
PRATIO_EPS = 0.01

# Spatial pre-filter applied to each frame as it is read, on the native grid,
# before the block-average and before any persistence filter.  None (the
# default) disables it.  An integer N requests an N x N median; a tuple
# (N, pct) requests the pct'th percentile over the same N x N neighbourhood --
# pct=50 is the median, pct=25 the lower quartile, which leans toward the darker
# (star- and cosmic-ray-free) end of the window.  N must be odd; N=1 is a no-op.
#
# The filter is NaN-aware: missing pixels are excluded from the neighbourhood
# rather than counted as data, and the percentile is taken over however many
# valid samples the window actually holds -- the spatial analogue of what
# _combine_rank does in time.  That matters because the mosaics' coverage
# boundary is ragged: at N=3 roughly 7% of the valid area sits in a window that
# touches missing data, and a NaN-blind filter darkens all of it.
MEDFILTER = None

# Invalidate the pixels one WFI contributed, as the frame is read and before
# anything else touches it.  None (the default) disables it.  An integer in
# {1, 2, 3} names the WFI to drop; a tuple (wfi, radius) also gives the radius
# [deg, measured from Sun center] inside which pixels are KEPT, so the wedge is
# blanked only outside it.  A bare integer uses MASK_WFI_RADIUS; an explicit
# radius of None or 0 removes the limit and blanks the whole wedge.
#
# Ownership is a geometric estimate, from the same CTRXWFIn/CTRYWFIn centroids
# `label_wfi` draws at: a pixel belongs to whichever CONTRIBUTING WFI's centroid
# is nearest, and one equidistant from two of them belongs to both, so it is
# invalidated under either one's mask.  Only WFIs with HAS_WFIn set take part --
# one that sat a frame out
# parks its centroid at a -1 sentinel, and letting that compete would hand it a
# corner of the frame and distort the surviving wedges.  The three centroids sit
# ~120 deg apart at ~1055 native px from frame center and rotate with the
# spacecraft, so the partition is rebuilt from each frame's own header.
#
# The keep-radius carries more weight than it looks: those three centroids are
# very nearly centered, so their wedges meet within ~10 px of the Sun and an
# unlimited mask takes out a 120-degree slice right down to the disk -- better
# than a third of the valid pixels, the inner corona among them.
MASK_WFI = None
MASK_WFI_RADIUS = 8.0          # [deg] default keep-radius (32 solar radii)

# A to-scale solar disk drawn at the center of the frame, for size reference.
DRAW_SUN     = True
SUN_DIAM_DEG = 0.6            # angular diameter of the drawn disk [deg]
SUN_COLOR    = (255, 255, 0)  # RGB

# Persistence of vision: how successive frames are combined before display.
#   'none'            -- no persistence, each frame rendered on its own
#   'exponential'     -- running IIR blend, weight EPSILON on the new frame
#                        (causal)
#   'rank'            -- pixelwise M_RANK'th-smallest value over a window of
#                        N_FRAMES frames CENTERED on the frame being rendered
#                        (non-causal; features aren't displaced in time)
#   'persistent-rank' -- the centered rank filter above, then a z-filter with
#                        weight KAPPA over the rank-filtered stream, holding the
#                        last good value across coverage gaps
PERSIST_MODE = 'none'
EPSILON  = 0.2   # 'exponential' only: weight of the incoming frame
N_FRAMES = 5     # rank modes: centered window length in frames (forced odd)
M_RANK   = 1     # rank modes: order statistic, 0=smallest .. N_FRAMES-1=largest
KAPPA    = 0.5   # 'persistent-rank' only: weight of the incoming rank value

SLUG = 'PUNCH MOSAIC'   # optional dataset label shown in the upper-left

# Annotation text: base font size [px] and the corner the data-type/timestamp
# pair sits in. FONT_SIZE is 2/3 of the historical 56 px; pass fontscale=1.5 to
# render_frame / RenderPUNCH to recover that old size (fontscale multiplies it).
FONT_SIZE = 56 * 2 / 3         # ~37 px
STAMP_POS = 'upper-right'      # 'upper-right' or 'lower-right'
# Inset [px] of every annotation from the frame edge: the slug, the data-type/
# timestamp pair, and the logos. It does NOT scale with fontscale. The logos
# fall back through `logogap` -> `logomargin` -> MARGIN, so a logo-only inset or
# a gap of its own can be set without disturbing the text.
MARGIN = 20

# Hue colorbar: a key to the 'pratio' palette (see _draw_huebar), drawn in the
# black lower-right margin. Tri-state, and None -- the default -- is automatic:
# the key appears under plane='pratio', whose colors are the only ones a
# one-dimensional bar describes, and nowhere else. True asks for it explicitly
# and raises under any other plane rather than drawing a key to colors the
# render does not use; False suppresses it, which is what a render meant to
# match an older frame wants.
HUEBAR = None
# Geometry of the bar, in annotation LINE-HEIGHTS rather than pixels, so the
# whole key follows `fontscale` exactly as the text does. At 8.8 x 0.9 the left
# end of the bar clears a crop_outer disk by some 38 px at the default margin;
# much past 13 line-heights it would run in under the data.
HUEBAR_LENGTH = 8.8
HUEBAR_THICK  = 0.9
# Tick positions, as ratios. The major ones carry a numeral; the minor ones are
# half as long and unlabeled. 0.5 is labeled because the bar is NOT linear in
# color: at PRATIO_K = 1.2 the warm-to-cool crossover sits at p = 0.60, and
# without a midpoint to measure against, the eye reads that asymmetry as a
# mistake rather than as the design.
HUEBAR_MAJOR = (0.0, 0.5, 1.0)
HUEBAR_MINOR = (0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9)
# What the key is called, and the numerals under the major ticks. pB/tB IS the
# degree of linear polarization, so the bar is named for the quantity rather
# than for the ratio that computes it -- and for the magnitude °pB/tB of a
# ptm-d product just as much as for a plain PTM's pB/tB, which is why this is
# one fixed string and not the plane label the corner annotation carries.
HUEBAR_LABEL = '% Polarization'

# Instrument labels: write "WFI1"/"WFI2"/"WFI3" at each contributing WFI's center,
# read from the header's CTRXWFIn/CTRYWFIn and gated on the HAS_WFIn flags. Off by
# default; drawn at the same size as the slug (FONT_SIZE * fontscale).
LABEL_WFI = False

# Sky overlays (both off by default). The PUNCH mosaics carry a celestial WCS
# (alternate key 'A', RA/Dec ARC projection) alongside the primary helioprojective
# one, so stars and solar-system bodies can be projected into the frame.
#   constellations : draw IAU constellation stick figures
#   planet_labels  : mark solar-system bodies (see PLANET_BODIES) with a text label
CONSTELLATION_COLOR = (90, 130, 210)     # RGB for the constellation lines
CONSTELLATION_MAX_ELONG = 47.0           # deg; clip constellation lines to within
                                         # this elongation (angular dist. from Sun)
PLANET_COLOR        = CONSTELLATION_COLOR   # markers + labels, same blue as the lines
# Bodies for the planet-label overlay: naked-eye planets + Moon + outer giants.
# Only those falling within the frame are drawn.
PLANET_BODIES = ('mercury', 'venus', 'mars', 'jupiter', 'saturn',
                 'uranus', 'neptune', 'moon')

# Public-domain constellation stick-figure lines (RA/Dec polylines), fetched from
# the BSD-licensed d3-celestial project and stashed next to this module:
#   https://github.com/ofrohn/d3-celestial  (data/constellations.lines.json)
_CONSTELLATION_FILE = Path(__file__).with_name('constellation_lines.json')
_constellation_cache = None   # (ra_flat, dec_flat, [(start, stop), ...]) once loaded

# Inner-corona composite: fill the central hole with the nearest-in-time frame
# from a second, narrower-field source -- CCOR (GOES-19), processed PUNCH/NFI,
# LASCO -- reprojected onto the PUNCH grid. Off unless a directory is given. The
# source is assumed to be in mean-solar-brightness (MSB), the same scale as
# PUNCH's B-sun, so inner_scale=1.0 is photometric; the inner corona is far
# brighter than the outer field, so lower it if it saturates the shared stretch.
INNER_GLOB   = '*.fits'
INNER_SCALE  = 1.0
INNER_CMAP   = None           # None -> blue (R/B-swapped) analog of the render cmap
_inner_index_cache = {}        # (dir, glob) -> sorted [(datetime, Path), ...]


class _Inherit:
    """Sentinel for an inner-corona knob that should take the main image's value
    for this call.  Distinct from None, which is a real setting for some of them
    -- inner_medfilter=None means "no spatial pre-filter", not "copy the main"."""
    __slots__ = ()

    def __repr__(self):
        return 'INHERIT'


INHERIT = _Inherit()


def _inherit(value, main):
    """Resolve an inner-corona knob: INHERIT takes the main image's value for
    this call, anything else stands on its own."""
    return main if value is INHERIT else value


# Persistence of vision for the inner-corona layer, run INDEPENDENTLY of the
# main image's.  _composite_inner lands the source on the PUNCH render grid, so
# from there on the layer is an ordinary array in the main image plane and the
# same machinery -- _combine_rank and the z-filter -- applies to it unchanged.
#
# INNER_PERSIST_MODE is the switch.  None (the default) leaves the inner corona
# unfiltered and composited at render time, exactly as before.  Any of the main
# modes ('none', 'exponential', 'rank', 'persistent-rank') instead keeps the
# layer separate all the way through the sequence and filters it on its own.
# It is the one knob here that never inherits, since inheriting would switch the
# feature on for everyone who merely set `inner_dir`.
#
# Every other knob defaults to INHERIT: whatever the main image is using in this
# call, so only the ones that differ need naming.  Pass a value explicitly --
# including None for inner_medfilter -- to break step with the main image.
#
# The window runs over OUTPUT FRAME SLOTS, not unique source files.  The source
# keeps its own cadence and _closest_inner picks the nearest one per output
# frame, so a 5-slot window may hold the same source frame more than once; in a
# rank filter that simply weights the repeated value more heavily.
INNER_PERSIST_MODE = None
INNER_EPSILON   = INHERIT
INNER_N_FRAMES  = INHERIT
INNER_M_RANK    = INHERIT
INNER_KAPPA     = INHERIT
INNER_MEDFILTER = INHERIT      # spatial pre-filter, applied after the resample

# Minimum-image subtraction: subtract a static per-pixel floor (e.g. the
# per-pixel 5th-percentile background built elsewhere) from each frame before
# the stretch, to remove the F-corona / stray-light / pedestal. Off unless a
# path is given. The floor is read raw (not through load_frame) so its
# invalid-marking large values survive, and cached by (path, mtime).
_min_image_cache = {}


def _plane_index(plane):
    """Resolve a polarization-plane selector to a 0-based index into the leading
    axis of a 3-D PTM/PAM cube: 0='B', 1='pB', 2='pBp' (aka pB'). Accepts either
    one of those names or an integer index. (The derived selector 'opB' is not a
    single stored plane; it is handled by _extract_plane, not here.)"""
    if isinstance(plane, str):
        try:
            return _PLANES[plane]
        except KeyError:
            raise ValueError(f"unknown plane {plane!r}; expected one of "
                             f"{sorted(_PLANES)}, 'opB', or an integer index")
    return int(plane)


def _is_mix_plane(plane):
    """True for a multi-plane color-mixing selector ('pBtB' or 'pratio', see
    _MIX_PLANES), which keeps several planes rather than reducing the cube to a
    single 2-D image."""
    return isinstance(plane, str) and plane.lower() in _MIX_PLANES


def _extract_plane(cube, plane):
    """Pull the requested plane (or planes) out of a 3-D PTM/PAM cube whose
    leading axis runs over (B, pB, pB'). For the stored planes, `plane` is a name
    or integer index resolved by _plane_index. The derived selector 'opB'
    (case-insensitive) instead returns the polarized-brightness magnitude
    sqrt(pB**2 + pB'**2), combining the pB and pB' planes rather than selecting
    one.

    The mix selector 'pBtB' returns a (2, H, W) stack of planes 0 and 1 -- the
    only selector that comes back with more than one plane. Those two planes are
    (tB, pB) in a regular PTM/PAM and (tB, °pB) in the ptm-d family, which
    already carries the magnitude in plane 1; either way the mix wants the first
    two stored planes, so the same index pair serves both, and the only
    difference is what the annotation calls plane 1 (see _pb_label).

    A cube too shallow for the request raises rather than IndexError-ing out of
    the subscript, since a 2-plane ptm-d reaching 'opB' is an easy mistake to
    make and the fix ('pB', which is already °pB there) is worth naming."""
    nz = cube.shape[0]
    if _is_mix_plane(plane):
        if nz < 2:
            raise ValueError(
                f"plane={plane!r} mixes two polarization planes into color "
                f"channels, but this cube has only {nz} plane(s)")
        return np.stack((cube[0], cube[1]))
    if isinstance(plane, str) and plane.lower() in ('opb', '°pb'):
        if nz < 3:
            raise ValueError(
                f"plane={plane!r} is built from the pB and pB' planes, but this "
                f"cube has only {nz}; the ptm-d family stores °pB as plane 1 "
                f"already, so use plane='pB' (or 'pBtB') for one of those")
        pB, pBp = cube[_PLANES['pB']], cube[_PLANES['pBp']]
        return np.sqrt(pB ** 2 + pBp ** 2)
    return cube[_plane_index(plane)]


def _pb_label(header=None):
    """What plane 1 of a polarized cube actually holds, as a label: 'pB' for a
    regular PTM/PAM, which stores the signed pB component, or '°pB' for the
    ptm-d family, whose plane 1 is already the magnitude sqrt(pB**2 + pB'**2).

    Read from OBSLAYR2 ('Polar_pB' vs 'Polar_opB'), which is PUNCH metadata
    rather than WCS and so survives _flatten_wcs_header. With no such card --
    an older file, or a header that never had one -- assume the regular
    product."""
    layer = str((header or {}).get('OBSLAYR2', '') or '').lower()
    return '°pB' if 'opb' in layer.split('_') else 'pB'


def _plane_label(plane, header=None):
    """Corner-annotation label for a polarization plane: 'tB' (total brightness,
    the 'B'/index-0 plane; the longer 'tB' form is preferred over 'B'), 'pB',
    "pB'", or '°pB' (the derived 'opB' magnitude). Accepts the same selectors as
    _extract_plane -- a name, an integer index into (B, pB, pB'), 'opB', or the
    mix selector 'pBtB', which labels as 'tB/pB' (or 'tB/°pB' on a ptm-d).

    `header` is consulted only for the mix label, and only to name what the
    second stored plane holds; see _pb_label."""
    if _is_mix_plane(plane):
        if plane.lower() == 'pratio':
            return f"{_pb_label(header)}/tB"
        return f"tB/{_pb_label(header)}"
    if isinstance(plane, str):
        return {'b': 'tB', 'tb': 'tB', 'pb': 'pB', 'pbp': "pB'",
                "pb'": "pB'", '°pb': '°pB', 'opb': '°pB'}[plane.lower()]
    return {0: 'tB', 1: 'pB', 2: "pB'"}[int(plane)]


def _map_planes(data, fn):
    """Apply a single-image function to `data`, which is either one 2-D frame or
    the (nchan, H, W) stack a mix plane carries. Lets the per-image steps of the
    pipeline -- anything that cannot simply broadcast over a leading channel
    axis -- stay written for one image and work for both."""
    if data.ndim == 2:
        return fn(data)
    return np.stack([fn(plane) for plane in data])


def _has_data(data):
    """Boolean (H, W) mask of the pixels holding a positive measurement, reduced
    over the channel axis when `data` is a mix stack: the channels of one frame
    come off a single mosaic, so they share one coverage footprint and a pixel
    counts as covered if any of them has data."""
    ok = np.isfinite(data) & (data > 0)
    return ok if ok.ndim == 2 else ok.any(axis=0)


# --------------------------------------------------------------------------- #
# Sky overlays (constellation lines and planet labels)
# --------------------------------------------------------------------------- #

def _load_constellation_lines():
    """Load the bundled constellation stick figures once, flattened for a single
    batched projection per frame. Returns (ra, dec, segments): 1-D RA/Dec arrays
    [deg] of every polyline vertex concatenated, and a list of (start, stop)
    index ranges, one per polyline, into those arrays."""
    global _constellation_cache
    if _constellation_cache is None:
        with open(_CONSTELLATION_FILE) as fh:
            gj = json.load(fh)
        ra, dec, segments = [], [], []
        for feat in gj['features']:
            for poly in feat['geometry']['coordinates']:
                arr = np.asarray(poly, dtype=float)      # (n, 2): [RA(-180..180), Dec]
                start = len(ra)
                ra.extend(arr[:, 0]); dec.extend(arr[:, 1])
                segments.append((start, len(ra)))
        _constellation_cache = (np.asarray(ra), np.asarray(dec), segments)
    return _constellation_cache


def _celestial_render_wcs(header, render_h):
    """Celestial (RA/Dec) WCS for the *rendered* grid. The mosaics store a
    celestial WCS as alternate key 'A' (falling back to deriving one from the
    helioprojective WCS), calibrated to the native NAXIS; it is rescaled here to
    the possibly-downsampled render grid the same way save_fits/_draw_sun handle
    the block-average (CRPIX toward the new center, CDELT up by the factor)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            w = WCS(header, key='A')
            if not w.has_celestial:
                raise ValueError('no celestial alternate WCS')
        except Exception:
            from punchbowl.data.wcs import calculate_celestial_wcs_from_helio
            w = calculate_celestial_wcs_from_helio(
                WCS(header).copy(), Time(header['DATE-OBS']),
                (header['NAXIS2'], header['NAXIS1']))
    factor = header['NAXIS2'] / render_h
    if factor != 1:
        w = w.deepcopy()
        w.wcs.crpix = (w.wcs.crpix - 0.5) / factor + 0.5
        w.wcs.cdelt = np.asarray(w.wcs.cdelt) * factor
    return w


def _sky_to_image(wcel, sky, render_h):
    """Project a SkyCoord to rendered-image pixel coords (x right, y down). The
    render flips the data vertically (np.flipud), so the WCS row is mirrored."""
    x, y = wcel.world_to_pixel(sky)
    return np.atleast_1d(np.asarray(x, float)), (render_h - 1) - np.atleast_1d(np.asarray(y, float))


def _draw_constellations(img, wcel, header, color, width, max_elong):
    """Draw the constellation stick figures onto `img` (a PIL image on the render
    grid) through the celestial WCS `wcel`. Vertices are projected in one batch.

    Everything is clipped to within `max_elong` degrees of the Sun: vertices
    beyond that elongation are dropped, and a segment straddling the limit is
    truncated at it. Because the helioprojective WCS is an ARC (zenithal
    equidistant) projection centered on the Sun, elongation is exactly a radial
    pixel distance from the frame center, so the limit is a circle there. A
    segment is also skipped if either endpoint is non-finite or the projection
    is implausibly long (a wrap artifact near the ARC far side)."""
    ra, dec, segments = _load_constellation_lines()
    xs, ys = _sky_to_image(wcel, SkyCoord(ra * u.deg, dec * u.deg, frame='icrs'),
                           img.height)
    draw = ImageDraw.Draw(img)
    W, H = img.width, img.height
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    deg_per_px = abs(header['CDELT2']) * (header['NAXIS2'] / H)
    limit = max_elong / deg_per_px               # elongation limit as a px radius
    rad = np.hypot(xs - cx, ys - cy)             # per-vertex elongation [px]
    max_seg = 0.5 * max(W, H)                     # px; longer => projection wrap

    def _clip(xi, yi, xo, yo):
        # Point where the segment from inside (xi,yi) to outside (xo,yo) crosses
        # the elongation-limit circle centered at (cx,cy).
        dx, dy = xo - xi, yo - yi
        fx, fy = xi - cx, yi - cy
        a = dx * dx + dy * dy
        if a == 0:
            return xi, yi
        b = 2 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - limit * limit
        disc = b * b - 4 * a * c
        if disc < 0:
            return xi, yi
        t = min(1.0, max(0.0, (-b + np.sqrt(disc)) / (2 * a)))
        return xi + t * dx, yi + t * dy

    for start, stop in segments:
        for i in range(start, stop - 1):
            x0, y0, x1, y1 = xs[i], ys[i], xs[i + 1], ys[i + 1]
            if not (np.isfinite(x0) and np.isfinite(y0)
                    and np.isfinite(x1) and np.isfinite(y1)):
                continue
            if abs(x1 - x0) > max_seg or abs(y1 - y0) > max_seg:
                continue
            in0, in1 = rad[i] <= limit, rad[i + 1] <= limit
            if not in0 and not in1:
                continue                          # both outside -> omit
            if in0 and not in1:
                x1, y1 = _clip(x0, y0, x1, y1)     # truncate at the limit
            elif in1 and not in0:
                x0, y0 = _clip(x1, y1, x0, y0)
            draw.line([(x0, y0), (x1, y1)], fill=color, width=width)


def _draw_planet_labels(img, wcel, header, bodies, color, font, marker_r):
    """Mark solar-system bodies within the frame with a small ring and a text
    label. Positions are geocentric-apparent (astropy get_body), matching the
    mosaics' Earth-centered observer metadata; only bodies landing inside the
    frame are drawn."""
    draw = ImageDraw.Draw(img)
    W, H = img.width, img.height
    t = Time(header['DATE-OBS'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name in bodies:
            try:
                body = get_body(name, t)
            except Exception:
                continue
            sky = SkyCoord(body.ra, body.dec, frame='icrs')
            xs, ys = _sky_to_image(wcel, sky, H)
            x, y = float(xs[0]), float(ys[0])
            if not (np.isfinite(x) and np.isfinite(y) and 0 <= x < W and 0 <= y < H):
                continue
            draw.ellipse([x - marker_r, y - marker_r, x + marker_r, y + marker_r],
                         outline=color, width=max(1, marker_r // 3))
            draw.text((x + marker_r + 4, y - marker_r), name.capitalize(),
                      fill=color, font=font)


# --------------------------------------------------------------------------- #
# Inner-corona composite
# --------------------------------------------------------------------------- #

def _draw_wfi_labels(img, header, font, color=(255, 255, 255)):
    """Label the center of each contributing WFI on the rendered frame.

    The mosaic header carries each instrument's center as a pixel coordinate on
    the native NAXIS grid (CTRXWFIn / CTRYWFIn, 0-based column and row, matching
    the data array) alongside a HAS_WFIn flag. A label is drawn only where the
    flag is set and both coordinates are present and positive -- a WFI that did
    not contribute leaves its center at a sentinel.

    Two conversions are needed. The render is downsampled from NAXIS to the
    output size, and it is flipped vertically (np.flipud), so the FITS row runs
    bottom-up while PIL's y runs top-down -- the same mirror `_sky_to_image`
    applies.
    """
    draw = ImageDraw.Draw(img)
    sx = img.width / float(header['NAXIS1'])
    sy = img.height / float(header['NAXIS2'])
    for i in (1, 2, 3):
        if not header.get(f'HAS_WFI{i}', 0):
            continue
        cx, cy = header.get(f'CTRXWFI{i}'), header.get(f'CTRYWFI{i}')
        if cx is None or cy is None or cx <= 0 or cy <= 0:
            continue
        x = cx * sx
        y = (img.height - 1) - cy * sy        # the render flips the data vertically
        if not (0 <= x < img.width and 0 <= y < img.height):
            continue
        draw.text((x, y), f'WFI{i}', fill=color, font=font, anchor='mm')


def _image_hdu(hdul):
    """First HDU carrying an image: HDU 1 for the compressed (CompImageHDU)
    products PUNCH and CCOR write, HDU 0 for the plain single-HDU FITS that LASCO
    and older pipelines produce."""
    for hdu in hdul:
        if hdu.header.get('NAXIS', 0) > 0 and hdu.data is not None:
            return hdu
    raise ValueError('no image HDU')


def _inner_index(inner_dir, glob_pat):
    """Timestamp index for an inner-corona directory, built once and cached: a
    sorted list of (datetime, Path). The stamp is read from the filename when it
    carries one -- YYYYMMDDThhmmss (CCOR) or YYYYMMDDhhmmss (PUNCH/NFI), the `T`
    being optional -- and otherwise from the file's own DATE-OBS header, which
    covers sources like LASCO whose names have no stamp. Unreadable files are
    skipped."""
    key = (str(inner_dir), glob_pat)
    if key not in _inner_index_cache:
        idx = []
        for f in Path(inner_dir).glob(glob_pat):
            m = re.search(r'(\d{8})T?(\d{6})', f.name)
            if m:
                idx.append((datetime.strptime(m.group(1) + m.group(2),
                                               '%Y%m%d%H%M%S'), f))
                continue
            try:                              # no stamp in the name -- ask the file
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    with fits.open(f) as hdul:
                        when = _image_hdu(hdul).header['DATE-OBS']
                idx.append((Time(when).to_datetime(), f))
            except Exception:
                pass
        _inner_index_cache[key] = sorted(idx)
    return _inner_index_cache[key]


def _closest_inner(inner_dir, when, glob_pat, max_dt):
    """Path of the inner-corona frame nearest `when` (a datetime), or None if the index
    is empty or the nearest frame is more than `max_dt` minutes away."""
    idx = _inner_index(inner_dir, glob_pat)
    if not idx:
        return None
    stamp, path = min(idx, key=lambda it: abs((it[0] - when).total_seconds()))
    if max_dt is not None and abs((stamp - when).total_seconds()) > max_dt * 60:
        return None
    return path


def _composite_inner(header, shape, inner_dir, glob_pat, max_dt,
                     inner_scale: float = 1.0, max_valid: float = None):
    """Reproject the nearest-in-time inner-corona frame onto the PUNCH render grid.

    `inner_scale` multiplies the source as it is read and `max_valid`, applied
    after that scaling, demotes anything above it to NaN -- the same ceiling
    load_frame puts on the main image.

    Returns (inner, valid) both of `shape` in the same (un-flipped) orientation as
    the freshly-loaded PUNCH data: `inner` the resampled MSB values and `valid` a
    boolean mask of the pixels actually covered by the source. Returns None when no
    suitable source frame is found.

    The resample maps each PUNCH render pixel through its helioprojective WCS to a
    sky angle and back through the source WCS to a source pixel, sampling there.
    Both are
    treated as plain angular (HPLN/HPLT) coordinates rather than observer-aware
    solar frames -- an angular alignment that is well-conditioned and sub-pixel
    accurate here since both observers sit ~1 AU from the Sun, and which avoids
    the degenerate full-frame Helioprojective transform reproject would attempt
    once sunpy has registered those frame types."""
    when = Time(header['DATE-OBS']).to_datetime()
    cfile = _closest_inner(inner_dir, when, glob_pat, max_dt)
    if cfile is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fits.open(cfile) as hdul:
            chdu = _image_hdu(hdul)
            # Scale on load, then apply the same ceiling the main image got at its
            # own load -- in that order, so the threshold is compared against the
            # values that will actually be displayed. Over-ceiling source pixels
            # become NaN, i.e. missing, exactly as they do for PUNCH, and are
            # knocked out here on the native grid before the resample can smear
            # them into their neighbours.
            cdata = chdu.data.astype(np.float32) * inner_scale
            if max_valid is not None:
                cdata = np.where(cdata > max_valid, np.nan, cdata)
            cwcs = WCS(chdu.header)
        wt = WCS(header).deepcopy()
        factor = header['NAXIS2'] / shape[0]
        if factor != 1:
            wt.wcs.crpix = (wt.wcs.crpix - 0.5) / factor + 0.5
            wt.wcs.cdelt = np.asarray(wt.wcs.cdelt) * factor

        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w]
        lon, lat = wt.all_pix2world(xx, yy, 0)      # PUNCH pixel -> HPLN/HPLT [deg]
        cx, cy = cwcs.all_world2pix(lon, lat, 0)    # -> source pixel
    ch, cw = cdata.shape
    valid = (np.isfinite(cx) & np.isfinite(cy)
             & (cx >= 0) & (cx <= cw - 1) & (cy >= 0) & (cy <= ch - 1))
    inner = map_coordinates(cdata, [cy, cx], order=1, mode='constant', cval=0.0)
    return inner, valid


def _min_image_for(path, shape):
    """Load a minimum/floor image (read raw so large invalid-markers survive) and
    return it resampled to `shape`. The file is cached by (path, mtime); the
    resample is a plain zoom, correct because the floor and the frame both tile
    the same full square field, just at different sampling."""
    path = Path(path)
    key = (str(path), path.stat().st_mtime)
    if key not in _min_image_cache:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with fits.open(path) as hdul:
                _min_image_cache[key] = hdul[1].data.astype(np.float32)
    floor = _min_image_cache[key]
    if floor.shape != tuple(shape):
        floor = zoom(floor, (shape[0] / floor.shape[0], shape[1] / floor.shape[1]),
                     order=1)
    return floor


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #

def _annotate(img: Image.Image, type_label: str, date_label: str, slug: str,
              font_size: float = FONT_SIZE, margin: int = MARGIN,
              stamp_pos: str = STAMP_POS, logo=None,
              logoheight: float = 4, logo_font_size=None,
              logomargin=None, logogap=None,
              huebar: bool = False,
              huebar_label: str = HUEBAR_LABEL) -> Image.Image:
    """Draw the slug in the upper-left, and the data-type / date-stamp pair in a
    right-hand corner chosen by `stamp_pos`, in the black margins outside the
    circular PUNCH FOV.

    stamp_pos='upper-right' (default) keeps the historical layout: the date on
    top with the data type just below it, growing downward from the top margin.
    stamp_pos='lower-right' anchors the pair to the bottom-right corner instead,
    with the data type ABOVE the timestamp so the two sit neatly in the
    otherwise-empty lower corner.

    `margin` is the inset [px] of every annotation from the frame edge, and
    doubles as the gap between adjacent logos. `logomargin` overrides it for the
    logos alone -- their left and bottom inset and the gap between them -- and
    `logogap` overrides that again for the gap alone. Each falls back to the one
    before it (logogap -> logomargin -> margin), so all three move together
    unless the narrower knob is given.

    If `logo` is given (a path to a transparency-capable image, e.g. a PNG), it
    is alpha-composited into the lower-left corner, scaled to `logoheight`
    annotation line-heights tall and inset by `logomargin` (by default the same
    `margin` the corner text uses). `logo` may instead be a tuple/list of paths,
    which are laid out side-by-side sharing a common bottom edge, `logogap`
    apart; pass a matching tuple/list for `logoheight` to size each one
    independently (a scalar sizes them all).

    `logo_font_size` overrides the font size [px] whose line-height the logo is
    scaled against, decoupling logo size from the annotation text; this is what
    render_frame's `logoscale` feeds. A tuple/list gives each logo in `logo` its
    own and must match it in length. None (default) uses `font_size`.

    `huebar` adds the 'pratio' hue key along the bottom-right, captioned with
    `huebar_label` (by default HUEBAR_LABEL, '% Polarization'). It shares this
    function's
    `margin` and line-height, and when `stamp_pos` is 'lower-right' it is lifted
    two lines so the key and the stamp stack in that corner rather than collide.
    See _draw_huebar.

    Sized for both analyst review and talk slides; text may slightly overrun the
    FOV margin at large sizes, which is fine."""
    pos = stamp_pos.lower().replace(' ', '-')
    if pos not in ('upper-right', 'lower-right'):
        raise ValueError(f"stamp_pos must be 'upper-right' or 'lower-right'; "
                         f"got {stamp_pos!r}")
    # `margin` is a pixel inset and declared int, but callers naturally pass
    # arithmetic like margin=20/2, which is a float.  Image.paste (the logo
    # block below) requires an integer box and raises on a float; every other
    # consumer here is ImageDraw.text, which takes floats without complaint.
    margin = int(round(margin))

    draw = ImageDraw.Draw(img)
    px = int(round(font_size))
    font = ImageFont.truetype(_FONT_PATH, px)
    step = px + 6                        # line-to-line advance

    if slug:
        draw.text((margin, margin), slug, fill='white', font=font)

    if logo:
        # One or several logos along the lower-left, alpha-composited so
        # transparency shows through. A tuple/list of paths lays them out
        # side-by-side (left to right); a tuple/list `logoheight` sizes each
        # independently, while a scalar applies to all. Each is scaled (aspect
        # preserved) to its height in line-heights, and all share a common bottom
        # edge inset by `lmargin` (`logomargin`, defaulting to `margin`), which
        # also sets the inset from the left edge; `lgap` (`logogap`, defaulting
        # to `lmargin`) is the gap between adjacent logos.
        logos = list(logo) if isinstance(logo, (tuple, list)) else [logo]
        heights = (list(logoheight) if isinstance(logoheight, (tuple, list))
                   else [logoheight] * len(logos))
        if len(heights) != len(logos):
            raise ValueError(f"logoheight has {len(heights)} entries but there "
                             f"are {len(logos)} logo(s)")
        # Font size each logo is scaled against: the annotation's own by
        # default, or a per-logo override (render_frame's `logoscale`).
        sizes = (list(logo_font_size) if isinstance(logo_font_size, (tuple, list))
                 else [font_size if logo_font_size is None else logo_font_size]
                      * len(logos))
        if len(sizes) != len(logos):
            raise ValueError(f"logoscale has {len(sizes)} entries but there "
                             f"are {len(logos)} logo(s)")
        # Rounded here rather than at the paste itself, so x stays integral as
        # it accumulates across logos and the spacing cannot drift by a pixel.
        lmargin = int(round(margin if logomargin is None else logomargin))
        lgap = lmargin if logogap is None else int(round(logogap))
        x = lmargin
        for path, lh, lfs in zip(logos, heights, sizes):
            lstep = int(round(lfs)) + 6    # this logo's line-to-line advance
            badge = Image.open(path).convert('RGBA')
            target_h = max(1, int(round(lh * lstep)))
            target_w = max(1, round(badge.width * target_h / badge.height))
            badge = badge.resize((target_w, target_h), Image.LANCZOS)
            img.paste(badge, (x, img.height - lmargin - target_h), badge)
            x += target_w + lgap         # gap before the next logo

    def _right(line, y):
        bbox = draw.textbbox((0, 0), line, font=font)
        draw.text((img.width - margin - (bbox[2] - bbox[0]), y),
                  line, fill='white', font=font)

    if pos == 'upper-right':
        # Date on top, data type below it, growing down from the top margin.
        y = margin
        for line in (date_label, type_label):
            _right(line, y)
            y += step
    else:
        # Bottom-up from the bottom margin: timestamp on the last line, data
        # type on the line above it.
        y = img.height - margin - px
        for line in (date_label, type_label):
            _right(line, y)
            y -= step

    if huebar:
        # Share the corner with a 'lower-right' stamp by sitting two lines above
        # it. An empty stamp (draw_timestamp=False) takes no room, so test the
        # strings rather than the position alone.
        off = (2 * step if pos == 'lower-right' and (date_label or type_label)
               else 0)
        _draw_huebar(img, huebar_label, font_size=font_size, margin=margin,
                     stamp_offset=off)

    return img


def _draw_huebar(img: Image.Image, label: str = HUEBAR_LABEL,
                 font_size: float = FONT_SIZE,
                 margin: int = MARGIN, stamp_offset: int = 0,
                 warm=PRATIO_WARM, cool=PRATIO_COOL, k: float = PRATIO_K,
                 length: float = HUEBAR_LENGTH, thick: float = HUEBAR_THICK,
                 major=HUEBAR_MAJOR, minor=HUEBAR_MINOR) -> Image.Image:
    """Draw the 'pratio' hue key in the black lower-right margin: a horizontal
    bar running from the unpolarized marker to the fully polarized one, with
    `label` above it and the major ticks numbered below, as percentages --
    pB/tB is the degree of linear polarization, so the bar runs 0% to 100%.

    The bar's axis is the ratio p itself, not the interpolation parameter: the
    gradient is sampled in p and warped through t = p**k exactly as _ratio_rgb
    warps it, so the color above a tick is the color a pixel of that ratio
    actually renders as. That makes the bar visibly asymmetric -- at the default
    k = 1.2 the warm-to-cool crossover lands at p = 0.60 rather than halfway --
    which is why 0.5 carries a numeral: with nothing to measure against, the eye
    reads the asymmetry as a mistake rather than as the design.

    It is drawn at full luminance, so what it shows is the marker pair itself.
    `gamma` therefore never enters here: _ratio_rgb applies gamma to the
    luminance alone, and the luminance along this bar is 1. For the same reason
    the bar carries no brightness gradient -- the markers share a Rec.601 luma
    by construction and every point between them inherits it -- so it reads as
    pure hue, which is exactly the claim the palette makes about the image.

    `length` and `thick` are in annotation line-heights rather than pixels, so
    the key scales with `fontscale` along with the text it sits beside. At the
    defaults the left end clears a crop_outer disk with room to spare; much past
    13 line-heights it runs in under the data.

    `stamp_offset` lifts the whole block by that many pixels, which _annotate
    uses to stack the key above a 'lower-right' timestamp. Lifting it carries
    the left end toward the frame center: at the default length the bar then
    grazes a crop_outer limb instead of clearing it by 38 px, and a longer one
    would cross it, so shorten it with `length` when the stamp has to share
    that corner."""
    draw = ImageDraw.Draw(img)
    px = int(round(font_size))
    step = px + 6                            # line-to-line advance, as _annotate
    font = ImageFont.truetype(_FONT_PATH, px)

    bar_len = int(round(length * step))
    bar_th = max(2, int(round(thick * step)))
    x1 = img.width - margin                  # right end, on the text margin
    x0 = x1 - bar_len
    gap = max(2, int(round(0.15 * step)))    # caption/bar and tick/numeral gaps
    t_major = max(2, int(round(0.22 * step)))
    t_minor = max(1, int(round(0.11 * step)))
    y_num = img.height - margin - stamp_offset - px     # top of the numeral row
    y_bar = y_num - gap - t_major - bar_th             # top of the bar

    # The gradient: p across the bar, warped to t exactly as _ratio_rgb does,
    # then the same lerp between the markers. Pixel centers, so the two ends
    # fall half a pixel inside p = 0 and p = 1 rather than exactly on them.
    pv = (np.arange(bar_len) + 0.5) / bar_len
    t = pv ** float(k)
    col = (1.0 - t)[:, None] * np.asarray(warm) + t[:, None] * np.asarray(cool)
    strip = (np.clip(col, 0.0, 1.0) * 255).round().astype(np.uint8)
    img.paste(Image.fromarray(np.repeat(strip[None], bar_th, axis=0)), (x0, y_bar))

    # Ticks hang below the bar; the numerals sit below those. The end numerals
    # are pushed inward to their own edges so neither overhangs the bar.
    for v in minor:
        xv = x0 + v * (bar_len - 1)
        draw.line([(xv, y_bar + bar_th), (xv, y_bar + bar_th + t_minor)],
                  fill='white', width=1)
    for v in major:
        xv = x0 + v * (bar_len - 1)
        draw.line([(xv, y_bar + bar_th), (xv, y_bar + bar_th + t_major)],
                  fill='white', width=1)
        s = f'{v * 100:g}%'
        w = draw.textbbox((0, 0), s, font=font)[2]
        draw.text((xv if v <= 0 else xv - w if v >= 1 else xv - w / 2, y_num),
                  s, fill='white', font=font)

    if label:
        # Flush with the right margin, like the corner annotation above it.
        bb = draw.textbbox((0, 0), label, font=font)
        draw.text((x1 - (bb[2] - bb[0]), y_bar - gap - px),
                  label, fill='white', font=font)
    return img


def _draw_sun(rgb, header, diam_deg: float = SUN_DIAM_DEG,
              color=SUN_COLOR):
    """Composite a to-scale solar disk into the center of an RGB array.

    The plate scale comes from the header's CDELT, rescaled for the downsample
    (the rendered array is smaller than NAXIS, so each output pixel covers
    proportionally more sky). The disk is centered on the array rather than on
    CRPIX; for these mosaics the two agree to within half a pixel at 4k.

    Anti-aliased by computing each pixel's fractional coverage analytically --
    alpha ramps linearly from 1 to 0 across the one-pixel band straddling the
    limb -- and alpha-compositing. That is smoother than a hard mask and
    cheaper than supersampling, which matters because at 0.6 deg the disk is
    only a few pixels across and a jagged limb would be obvious."""
    h, w = rgb.shape[:2]
    deg_per_px = abs(header['CDELT2']) * (header['NAXIS2'] / h)
    radius = 0.5 * diam_deg / deg_per_px          # [output px]

    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    # Work in a small box around the disk rather than over the whole frame.
    pad = int(np.ceil(radius)) + 2
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.hypot(yy - cy, xx - cx)
    alpha = np.clip(radius + 0.5 - dist, 0.0, 1.0)[..., np.newaxis]

    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    blended = patch * (1 - alpha) + np.asarray(color, np.float32) * alpha
    rgb[y0:y1, x0:x1] = np.rint(blended).astype(np.uint8)
    return rgb


_ELON_CACHE = {}


def _elongation_scale(shape, header, eps_power: float = EPS_POWER,
                      eps0: float = EPS0):
    """Per-pixel radial weight (eps/eps0)**eps_power for the (downsampled) render
    grid, where eps is a pixel's elongation -- its angular distance from the Sun
    in the image plane [deg] -- and eps0 the datum elongation at which the weight
    is unity. Returns a float32 array shaped like `shape`.

    The PUNCH mosaics use a Sun-centred zenithal-equidistant (HPLN/HPLT-ARC)
    projection, so a pixel's elongation is simply its radial distance from the
    reference point in the projection plane:

        wx = CRVAL1 + CDELT1 * (x - CRPIX1),   wy likewise for y   (FITS 1-indexed)
        eps = hypot(wx, wy)                                          [deg]

    CDELT/CRPIX are rescaled for the downsample exactly as save_fits and
    _draw_sun do (bigger output pixels cover proportionally more sky). The map is
    cached on the WCS and parameters, which are constant across a data set, so
    the grid is built only once and every subsequent frame reuses it."""
    h, w = shape
    factor = header['NAXIS2'] / h                 # native -> downsampled
    cd1, cd2 = header['CDELT1'] * factor, header['CDELT2'] * factor
    cp1 = (header['CRPIX1'] - 0.5) / factor + 0.5
    cp2 = (header['CRPIX2'] - 0.5) / factor + 0.5
    cv1, cv2 = header.get('CRVAL1', 0.0), header.get('CRVAL2', 0.0)

    key = (h, w, cd1, cd2, cp1, cp2, cv1, cv2, eps_power, eps0)
    scale = _ELON_CACHE.get(key)
    if scale is None:
        x = np.arange(1, w + 1)                   # FITS 1-indexed pixel centres
        y = np.arange(1, h + 1)
        wx = cv1 + cd1 * (x - cp1)
        wy = cv2 + cd2 * (y - cp2)
        eps = np.hypot(wy[:, np.newaxis], wx[np.newaxis, :])   # [deg], (h, w)
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = ((eps / eps0) ** eps_power).astype(np.float32)
        _ELON_CACHE[key] = scale
    return scale


# --------------------------------------------------------------------------- #
# Load / render / persistence
# --------------------------------------------------------------------------- #

def load_frame(fits_path: Path, out_size: int = OUT_SIZE,
               min_valid: float = MIN_VALID, max_valid: float = MAX_VALID,
               plane=PLANE, medfilter=MEDFILTER, mask_wfi=MASK_WFI):
    """Read one PUNCH FITS mosaic and return (data, header), block-averaged down
    to out_size x out_size. Averaging happens in linear (B-sun) units, before any
    stretching, so the downsample doesn't distort the photometric scaling; doing
    it here rather than at render time also keeps the persistence window small.

    Polarized products (PTM/PAM) store a 3-D cube whose leading axis runs over
    (B, pB, pB'); `plane` selects which 2-D plane to render (a name from
    {'B','pB','pBp'/"pB'"} or an integer index, default 'B'). The derived
    selector 'opB' instead renders the polarized-brightness magnitude
    sqrt(pB**2 + pB'**2). 2-D products (CTM/CAM) are used as-is and `plane` is
    ignored.

    `plane='pBtB'` is the exception to "returns a 2-D frame": it keeps planes 0
    and 1 and hands back a (2, out_size, out_size) stack for render_frame to mix
    into color channels. Everything the pipeline does to a frame -- the validity
    thresholds, the WFI mask, the pre-filter, the block-average, and downstream
    the persistence filters, the radial scaling and the F-corona subtraction --
    is applied to each plane alike. It needs a polarized product and raises on a
    single-plane one (CTM/CAM).

    Values below `min_valid` (or above `max_valid`) are demoted to NaN before
    averaging: uncovered mosaic pixels arrive as zeros rather than NaN, and this
    catches those along with noise excursions, so they neither drag down the
    block average nor count as samples in the rank filter. Every persistence mode
    inherits the threshold, since they all treat non-finite as missing.

    `medfilter` applies a spatial percentile pre-filter to the native-resolution
    frame, after those thresholds and before the block-average: an integer N for
    an N x N median, or a tuple (N, pct) for the pct'th percentile over the same
    neighbourhood -- pct=25, say, leans toward the darker end and suppresses
    stars and cosmic rays harder than a median does. It is NaN-aware, so missing
    pixels are left out of the neighbourhood rather than counted as zero, and
    None (the default) disables it.

    `mask_wfi` drops one instrument's contribution: an integer in {1, 2, 3}, or
    a tuple (wfi, radius) that also sets the keep-radius in degrees from the Sun
    (a bare integer uses MASK_WFI_RADIUS, 8 deg). Ownership is estimated from
    the header's WFI centroids, and the mask is applied ahead of `medfilter` so
    the dropped values cannot leak into their neighbours. None (the default)
    disables it."""
    with fits.open(fits_path) as hdul:
        header = hdul[1].header
        data = hdul[1].data                      # 'PRIMARY DATA ARRAY' HDU
    return _process_frame(data, header, out_size, min_valid, max_valid, plane,
                          medfilter, mask_wfi)


def _medfilter_spec(medfilter):
    """Resolve the `medfilter` argument to a (size, percentile) pair, or None
    when no filtering is wanted.  An integer N means an N x N median, i.e.
    (N, 50); a tuple/list (N, pct) sets the percentile explicitly.  None, False
    and N=1 all resolve to None, the no-op."""
    if medfilter is None or medfilter is False:
        return None
    if isinstance(medfilter, (tuple, list)):
        if len(medfilter) != 2:
            raise ValueError(f"medfilter tuple must be (size, percentile); "
                             f"got {medfilter!r}")
        size, pct = medfilter
    else:
        size, pct = medfilter, 50.0
    size, pct = int(size), float(pct)
    if size < 1 or size % 2 == 0:
        raise ValueError(f"medfilter size must be a positive odd integer; "
                         f"got {size}")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"medfilter percentile must be in [0, 100]; got {pct}")
    return None if size == 1 else (size, pct)


def _percentile_filter_nan(data, size: int, pct: float,
                           _budget: int = 512 * 1024 ** 2):
    """NaN-aware `size` x `size` percentile filter, applied in linear units.

    Non-finite pixels are treated as missing rather than as data: they are left
    out of each neighbourhood, and the percentile is taken over however many
    valid samples that window actually holds.  That keeps the meaning of `pct`
    fixed no matter how much of the window is missing -- 0 stays the minimum, 50
    the median, 100 the maximum -- and is the spatial analogue of the way
    _combine_rank reads its order statistic over a temporal window.  It matters
    here because the mosaics' coverage boundary is ragged: filling the holes
    with a sentinel instead would drag a dark fringe around every edge.

    Only pixels that were already valid are rewritten: a window centred on a
    missing pixel often holds valid neighbours, and filling it in would dilate
    the coverage footprint rather than filter it, so the frame's set of valid
    pixels is exactly preserved.

    The frame is padded with NaN, i.e. treated as missing beyond the edge, so
    the filter neither wraps nor smears the border inward.

    The window stack is built one horizontal strip at a time, so peak memory
    stays near `_budget` bytes whatever `size` is; a full 7 x 7 stack over a
    4096 x 4096 frame would otherwise run to several gigabytes."""
    n = int(size)
    if n <= 1:
        return data
    pad = n // 2
    h, w = data.shape
    q = pct / 100.0
    padded = np.pad(data, pad, mode='constant', constant_values=np.nan)
    out = np.empty_like(data)
    rows = max(1, int(_budget // (n * n * w * 4)))        # strip height [rows]
    stack = None
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        bh = y1 - y0
        if stack is None or stack.shape[1] != bh:
            stack = np.empty((n * n, bh, w), np.float32)
        for i, (dy, dx) in enumerate(np.ndindex(n, n)):
            stack[i] = padded[y0 + dy:y0 + dy + bh, dx:dx + w]
        missing = ~np.isfinite(stack)
        k = (n * n) - missing.sum(axis=0)       # valid samples per output pixel
        # Sort with the missing pushed to the high end, so the first k entries
        # along the stack axis are exactly the valid samples, ascending.
        np.copyto(stack, np.float32(np.inf), where=missing)
        del missing
        stack.sort(axis=0)
        idx = np.rint(q * np.maximum(k - 1, 0)).astype(np.intp)
        vals = np.take_along_axis(stack, idx[np.newaxis], axis=0)[0]
        # Only already-valid pixels are rewritten.  A window centred on a
        # missing pixel may well hold valid neighbours, and taking its
        # percentile would quietly dilate the coverage footprint by `pad`
        # pixels a frame -- inpainting the ragged edge rather than filtering
        # it.  Missing stays missing.
        out[y0:y1] = np.where(np.isfinite(data[y0:y1]), vals, np.nan)
    return out


def _mask_wfi_spec(mask_wfi, default_radius: float = MASK_WFI_RADIUS):
    """Resolve the `mask_wfi` argument to a (wfi, radius_deg) pair, or None when
    no masking is wanted.  `radius_deg` is None for "no radial limit".

    An integer names the WFI and takes `default_radius`; a tuple (wfi, radius)
    overrides it, where a radius of None or 0 drops the limit -- both spellings
    of "blank the whole wedge" collapse to None here so the caller has one case
    to handle."""
    if mask_wfi is None or mask_wfi is False:
        return None
    if isinstance(mask_wfi, (tuple, list)):
        if len(mask_wfi) != 2:
            raise ValueError(f"mask_wfi tuple must be (wfi, radius); "
                             f"got {mask_wfi!r}")
        wfi, radius = mask_wfi
    else:
        wfi, radius = mask_wfi, default_radius
    wfi = int(wfi)
    if wfi not in (1, 2, 3):
        raise ValueError(f"mask_wfi must name WFI 1, 2 or 3; got {wfi}")
    if radius is None:
        return wfi, None
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError(f"mask_wfi radius must be a non-negative number of "
                         f"degrees; got {radius}")
    return wfi, (radius or None)


def _wfi_mask(header, shape, wfi: int, radius_deg=None):
    """Boolean mask, shaped like `shape`, of the pixels to invalidate for `wfi`:
    those nearer that WFI's centroid than any other contributing WFI's and --
    when `radius_deg` is given -- farther than that from the Sun.  Returns None
    when the named WFI did not contribute to this frame, so there is nothing to
    mask and the frame should pass through untouched.

    Ownership is estimated from the header's CTRXWFIn/CTRYWFIn centroids, gated
    on HAS_WFIn and positive coordinates exactly as `_draw_wfi_labels` gates its
    labels: a WFI that sat the frame out leaves its centroid at a -1 sentinel,
    which must not be allowed to compete.

    The test is run as half-planes rather than a distance argmin.  A pixel p is
    nearer Ct than Cj iff (p - M) . (Cj - Ct) <= 0, where M is the midpoint of
    the two centroids -- the perpendicular bisector, written so the arithmetic
    stays near the origin instead of squaring coordinates of order 4000.  With
    at most two rivals the wedge is an intersection of two half-planes, built
    from a pair of 1-D ramps; the argmin form would instead materialize three
    full distance maps (~190 MB at 4096**2) to throw two of them away.

    That comparison is inclusive, so a pixel equidistant from two centroids
    belongs to both and is invalidated by either one's mask.  The three wedges
    are therefore not quite a partition -- deliberately, since an ambiguous
    pixel is better dropped than kept.

    Centroids are 0-based native pixel coordinates matching the data array, so
    on the native grid this needs no scaling and -- unlike the label drawing,
    which works on the flipped render -- no vertical flip.  `shape` is still
    rescaled for the general case of a grid already downsampled from NAXIS."""
    cents = {}
    for i in (1, 2, 3):
        if not header.get(f'HAS_WFI{i}', 0):
            continue
        cx, cy = header.get(f'CTRXWFI{i}'), header.get(f'CTRYWFI{i}')
        if cx is None or cy is None or cx <= 0 or cy <= 0:
            continue
        cents[i] = (float(cx), float(cy))

    if wfi not in cents:
        return None                     # that WFI contributed nothing here

    h, w = shape[:2]
    factor = header['NAXIS2'] / h       # native -> this grid; 1.0 on the native one
    # Pixel centres of this grid, expressed in native (centroid) coordinates.
    # float64 because pixels do land within ~1e-5 px of a bisector, close enough
    # that float32 puts them on the arbitrary side of it.
    xx = ((np.arange(w, dtype=np.float64) + 0.5) * factor - 0.5)
    yy = ((np.arange(h, dtype=np.float64) + 0.5) * factor - 0.5)

    tx, ty = cents[wfi]
    own = np.ones((h, w), bool)
    for j, (jx, jy) in cents.items():
        if j == wfi:
            continue
        mx, my = 0.5 * (tx + jx), 0.5 * (ty + jy)
        dx, dy = jx - tx, jy - ty
        # Inclusive (<=), so a pixel exactly on a bisector belongs to BOTH of
        # its neighbours and is invalidated under either one's mask.  That is
        # the safe direction here: dropping an ambiguous pixel costs nothing,
        # keeping a bad one does.
        own &= ((xx - mx)[np.newaxis, :] * dx
                + (yy - my)[:, np.newaxis] * dy) <= 0.0

    if radius_deg:
        # Same centered-disk construction the crop_inner/crop_outer radii use,
        # so the two agree pixel for pixel; only the units differ, and the
        # conversion lives here.
        radius_src = radius_deg / abs(header['CDELT2'])        # [native px]
        own &= ~_crop_disk((h, w), header, radius_src)
    return own


# WCS axis-3 keyword roots to strip when a 3-D cube is reduced to one plane.
# Matches the simple per-axis cards (CRPIX3, CDELT3, ... CROTA3), the PC/CD cross
# terms that touch axis 3 (PCi_3 / PC3_j, CDi_3 / CD3_j), and the axis-3 PV/PS
# parameter cards (PV3_m / PS3_m) -- each with an optional trailing alternate-WCS
# key letter. It deliberately does NOT match PVi_3 (parameter 3 of axis i), nor
# PUNCH metadata that merely ends in '3' (OBSLAYR3, HAS_WFI3, CTR[XY]WFI3), which
# the WFI mask and other overlays still read.
_WCS_AXIS3_RE = re.compile(
    r'^(?:'
    r'C(?:RPIX|DELT|TYPE|RVAL|NAME|UNIT|ROTA)3'   # CRPIX3 / CDELT3 / ... / CROTA3
    r'|PC\d+_0*3|PC0*3_\d+'                        # PC cross terms touching axis 3
    r'|CD\d+_0*3|CD0*3_\d+'                        # CD cross terms touching axis 3
    r'|P[VS]0*3_\d+'                               # PV3_m / PS3_m (axis-3 params)
    r')[A-Z]?$')


def _flatten_wcs_header(header):
    """Return a copy of `header` with the 3rd (STOKES) WCS axis dropped, so it
    describes the single 2-D plane `_extract_plane` pulled from a PTM/PAM cube.

    PTM/PAM mosaics store a 3-D WCS (HPLN, HPLT, STOKES) in both the primary and
    the alternate 'A' (celestial) systems. Once the data is a single plane, every
    WCS(header) built downstream -- _composite_inner's resample, the celestial
    render WCS, the constellation and planet overlays -- must be 2-D, or astropy
    rejects the (x, y, origin) pixel calls the render path makes with a 3-D
    projection. Only WCS axis-3 keywords are removed (see `_WCS_AXIS3_RE`); the
    non-WCS '...3' cards PUNCH keeps (OBSLAYR3, HAS_WFI3, CTR[XY]WFI3) survive so
    `mask_wfi` and friends still see them. NAXIS/NAXIS3 and WCSAXES[A] are reset
    to the 2-D geometry."""
    hdr = header.copy()
    for k in list(hdr.keys()):
        if k and _WCS_AXIS3_RE.match(k):
            del hdr[k]
    if 'NAXIS3' in hdr:
        del hdr['NAXIS3']
    if int(hdr.get('NAXIS', 2)) >= 3:
        hdr['NAXIS'] = 2
    for wk in ('WCSAXES', 'WCSAXESA'):
        if wk in hdr and int(hdr[wk]) >= 3:
            hdr[wk] = 2
    return hdr


def _process_frame(data, header, out_size, min_valid, max_valid, plane,
                   medfilter=MEDFILTER, mask_wfi=MASK_WFI):
    """Shared post-read prep for a raw (data, header): pick the plane of a 3-D
    cube, demote out-of-range pixels to NaN, optionally invalidate one WFI's
    wedge (`mask_wfi`), optionally apply the `medfilter` spatial pre-filter, and
    block-average to out_size. Used by both load_frame (from a file) and
    show_frame (from a file or NDCube).

    The pre-filter sits on the native grid between the validity thresholds and
    the block-average: after the thresholds so uncovered pixels are already NaN
    and cannot drag their neighbours down, and before the average so spikes are
    removed outright rather than smeared across a downsampled pixel.

    The WFI mask goes ahead of the pre-filter, and the order is load-bearing in
    both directions. Masking first keeps the dropped WFI's values out of the
    neighbourhoods just across the wedge boundary, where a NaN-blind filter
    would otherwise smear them a few pixels into good territory; and because
    the pre-filter only rewrites pixels that were already valid, the masked
    pixels stay masked instead of being quietly inpainted from their
    surviving neighbours."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 3:                           # PTM/PAM cube: (B, pB, pB')
        data = _extract_plane(data, plane)
        header = _flatten_wcs_header(header)      # drop the STOKES WCS axis
    elif _is_mix_plane(plane):
        # A mix selector has nothing to mix in a single-plane product. Catching
        # it here, at the read, is the whole point: the alternative is a frame
        # that renders as a plausible-looking monochrome image under a selector
        # that promised two channels.
        raise ValueError(
            f"plane={plane!r} mixes two polarization planes into color channels "
            f"and so needs a polarized product -- a PTM/PAM cube, or one of the "
            f"ptm-d family, whose plane 1 is already °pB. This frame is a "
            f"single {' x '.join(str(n) for n in data.shape)} plane "
            f"({header.get('TYPECODE', '?')}{header.get('OBSCODE', '')}, "
            f"OBS-MODE {header.get('OBS-MODE', '?')!r})")

    # From here `data` is either one 2-D image or, under a mix selector, a
    # (nchan, H, W) stack of them -- so every step below is elementwise (and
    # broadcasts over a leading channel axis of its own accord), goes through
    # _map_planes to run per plane, or is written against data.shape[-2:].
    # NaN-safe: the comparison is False for existing NaNs, which stay NaN.
    data = np.where(data < min_valid, np.nan, data)
    data = np.where(data > max_valid, np.nan, data)

    wspec = _mask_wfi_spec(mask_wfi)
    if wspec is not None:
        drop = _wfi_mask(header, data.shape[-2:], *wspec)
        if drop is not None:            # None => that WFI sat this frame out
            data = np.where(drop, np.nan, data)

    spec = _medfilter_spec(medfilter)
    if spec is not None:
        data = _map_planes(data, lambda img: _percentile_filter_nan(img, *spec))

    h, w = data.shape[-2:]
    factor = h // out_size
    if factor > 1:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN blocks
            data = np.nanmean(
                data.reshape(data.shape[:-2]
                             + (out_size, factor, out_size, factor)),
                axis=(-3, -1))
    return data, header


def _mask_or(masks):
    """Union of a set of inner-filled masks, skipping the Nones from frames that
    matched no source.  A filtered value is drawn from a whole window, so a pixel
    counts as inner if any contributing frame filled it -- which also keeps the
    crop from biting into the fill at its time-varying edge."""
    out = None
    for mk in masks:
        if mk is None:
            continue
        out = mk if out is None else (out | mk)
    return out


def _merge_inner(data, header, inner, inner_valid, crop_inner=None,
                 crop_knockout: bool = False):
    """Composite an already-prepared inner-corona layer into `data`, returning
    (data, filled).

    Split out of _apply_inner so one fill rule serves both callers: the
    read-and-composite path below, and the separately-filtered layer, which
    reaches here having already been through its own persistence filter.

    Without `crop_inner` the source fills whatever PUNCH is missing, wherever it
    reaches.  With a crop, its radius is the ENTIRE boundary between the two
    datasets: the source owns everything inside the disk that it reaches, and
    nothing outside it -- the crop doubles as an outer radius on the source. The
    seam is then purely geometric and identical in every frame, so pixels near it
    can't flip between the two sources as PUNCH validity comes and goes from one
    frame to the next.

    `crop_knockout` finishes the crop here rather than leaving it to render time:
    the pixels inside crop_inner that the source does NOT reach are marked
    missing (NaN) instead of keeping their PUNCH values.

    Under a mix plane `data` is a (nchan, H, W) stack while `inner` is one image,
    so the source fills every channel with the same values -- which is the honest
    reading of an unpolarized inner-corona source, and renders the filled region
    neutral under the 'pBtB' mix (R = B = G). `filled` stays 2-D either way: the
    channels share one coverage footprint (see _has_data), so the fill rule is a
    property of the pixel, not of the channel."""
    if crop_inner is None:
        fill = inner_valid & ~_has_data(data)
    else:
        disk = _crop_disk(data.shape[-2:], header, crop_inner)
        fill = inner_valid & disk
    data = np.where(fill, inner, data)
    if crop_inner is not None and crop_knockout:
        data = np.where(disk & ~fill, np.nan, data)
    return data, fill


def _apply_inner(data, header, inner_dir, inner_scale=INNER_SCALE,
                 inner_glob=INNER_GLOB, inner_max_dt=None, crop_inner=None,
                 crop_knockout: bool = False, max_valid: float = None):
    """Composite the nearest-in-time inner-corona frame into `data` (un-flipped,
    linear units) and return (data, filled) -- `filled` the boolean mask of the
    pixels that came from the source, or None when no suitable source frame was
    found (in which case `data` is returned untouched).

    Without `crop_inner` the source fills whatever PUNCH is missing, wherever it
    reaches. With `crop_inner` that radius becomes the whole boundary between the
    two datasets -- it doubles as an outer radius on the source, which owns every
    pixel it reaches inside the disk and none outside it. That drops the ragged
    "lemon" of the WFI invalid region as a seam (it would otherwise cut across
    the inner data) and, because the remaining seam is purely geometric, stops
    pixels near it from flipping between sources as PUNCH validity changes from
    one frame to the next.

    `inner_scale` and `max_valid` are applied to the source as it is read, in that
    order, so a source pixel over the ceiling arrives here as NaN and fills as
    missing -- dark, and treated as absent by any persistence filter downstream.

    `crop_knockout` finishes the crop here rather than leaving it to render time:
    the pixels inside crop_inner that the source does NOT reach are marked
    missing (NaN) instead of keeping their PUNCH values. That matters only when
    the composite runs ahead of a persistence filter (inner_filt), where those
    doomed PUNCH pixels would otherwise feed the filter -- and, in
    'persistent-rank', be held across gaps -- before being blacked out at the
    end anyway. render_frame's crop then just paints the same pixels black."""
    comp = _composite_inner(header, data.shape[-2:], inner_dir, inner_glob,
                            inner_max_dt, inner_scale=inner_scale,
                            max_valid=max_valid)
    if comp is None:
        return data, None
    # `comp` is already scaled and ceiling-checked, from the read.
    return _merge_inner(data, header, comp[0], comp[1], crop_inner, crop_knockout)


def _crop_disk(shape, header, radius_src):
    """Boolean mask of the centered disk of `radius_src` SOURCE pixels (native FITS
    resolution, before the downsample), rescaled to a `shape` render grid the same
    way _draw_sun does. Centered, so the render's vertical flip leaves it alone."""
    h, w = shape[:2]
    radius = radius_src * (h / header['NAXIS2'])          # [render px]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2


def _as_cmap(c):
    """Resolve a colormap argument: a matplotlib Colormap (or any callable mapping
    normalized [0,1] to RGBA) passes through unchanged, a string is looked up by
    name -- 'magma', 'viridis', 'Blues_r', any registered matplotlib colormap."""
    return matplotlib.colormaps[c] if isinstance(c, str) else c


def _neg_pb_gain(neg_pb=NEG_PB):
    """Resolve the `neg_pb` argument to a gain on |pB|, or 0.0 for off: None and
    False disable the flag, True takes the module default NEG_PB_GAIN, and a
    number is the gain itself.  True is checked before the numeric cast on
    purpose -- bool is a subclass of int, and float(True) would otherwise read
    as a gain of 1."""
    if neg_pb is None or neg_pb is False:
        return 0.0
    if neg_pb is True:
        return float(NEG_PB_GAIN)
    gain = float(neg_pb)
    if gain < 0:
        raise ValueError(f"neg_pb is a gain on |pB| and must be >= 0; "
                         f"got {gain}. Pass False to turn the flag off")
    return gain


def _mix_rgb(data, vmin, vmax, gamma, neg_pb=NEG_PB):
    """Mix a two-plane frame into a gamma-encoded RGB image for the 'pBtB' plane
    selector: R gets tB, B gets pB, and G gets the mean of the two.

    `data` is the (2, H, W) stack _extract_plane builds (plane 0 = tB, plane 1 =
    pB, or °pB in the ptm-d family); the result is an (H, W, 3) float array in
    [0, 1], ready to be scaled to bytes.

    The ORDER of operations is the whole reason this exists as its own function.
    Each plane is put on the same linear vmin..vmax scale AND CLIPPED THERE, on
    its own; the channels are mixed next; the display gamma goes on last, to the
    mixed channels. That is also why this path does not go through matplotlib:
    PowerNorm welds its gamma to its normalization, and here the mix has to sit
    between the two.

    Clipping per plane, BEFORE the mix, is the part that is easy to get wrong.
    Mix first and a tB that runs over vmax pours into green, which no longer has
    anywhere to put it: at a planet tB can sit several times the ceiling, so
    0.5 x (ntb + npb) pegs green at 1 while blue stays where the real pB put it,
    and Venus renders pale yellow rather than orange. Clipping each plane first
    makes that impossible -- green is the mean of exactly the two values red and
    blue are showing, so it can rise above red only where pB genuinely exceeds
    tB. It is also what mixing two already-rendered 8-bit frames does, so the
    mix agrees with a hand composite of the tB and pB renders.

    The gamma, by contrast, stays AFTER the mix on purpose. Green is then the
    mean of two brightnesses rather than of two gamma-encoded codes, which holds
    the unpolarized end of the scale at G/R = 2**-gamma -- amber, not a fully
    saturated orange. That bounded chroma swing is wanted, not a compromise: it
    keeps Helmholtz-Kohlrausch from inflating the apparent brightness of the
    most strongly colored pixels, so luminance in the mix still reads as
    brightness. Gamma first would widen the swing and buy nothing.

    Green is exact in either space. The normalization is affine with the same
    vmin and vmax for both planes and the two weights sum to 1, so once each
    plane is clipped the mean of the normalized planes is identical to the
    normalized mean of the planes -- the mix can be read in B-sun or in display
    units and means the same thing.

    Missing pixels (NaN) read as vmin, i.e. black, exactly as the single-plane
    path does. A pB below vmin -- a negative one included -- clips to zero and
    takes blue with it, so the pixel goes warm and dark. It no longer drags
    green below half of red, as it did while the clip came last; that darkening
    was never calibrated to anything, since its depth was set by how far under
    the floor the noise happened to land and the floor is vmin, not zero. Use
    `neg_pb` to see those pixels, not the green channel.

    One stretch serves both channels, deliberately. pB runs well below tB
    everywhere in the corona, so the blue channel is the dimmer one by the real
    ratio of the two quantities -- which is the information the mix is there to
    show. The display gamma compresses that ratio on the way out (at the default
    1/2.4 a pB of tB/5 reads as 51% of red, not 20%), so the polarized signal
    stays legible without a stretch of its own.

    `neg_pb` (see NEG_PB) flags pixels where pB has gone negative, which it
    cannot physically do: the red channel gets an extra gain x |pB|, so those
    pixels burn red instead of merely going dark. The lift is computed in linear
    B-sun units from the stored pB and divided by the same (vmax - vmin) as
    everything else, NOT taken off the normalized plane -- npb carries the -vmin
    offset, so "negative" there would mean "below vmin" rather than below zero,
    and the two part company as soon as vmin is not 0. Red only, as asked: green
    and blue still show what the mix would have shown, so the flagged pixel
    keeps reporting its own (bad) values underneath the marker.

    Missing pixels are read off the stored plane before the NaN fill and never
    flagged -- otherwise a vmin below zero would redden the gaps in the mosaic.
    That is also why the flag needs a `min_valid` at or below zero upstream: the
    default floor is positive and turns every negative pixel into a missing one
    at the read, leaving nothing here to mark."""
    lo, hi = float(vmin), float(vmax)
    span = hi - lo
    planes = []
    for z in (0, 1):
        img = np.nan_to_num(np.asarray(data[z], dtype=np.float64),
                            nan=lo, posinf=hi, neginf=lo)
        planes.append(np.clip((img - lo) / span, 0.0, 1.0))
    ntb, npb = planes

    red = ntb
    gain = _neg_pb_gain(neg_pb)
    if gain:
        # Subtract gain x (the negative part of pB) from red alone. The term is
        # <= 0, so this LIFTS red wherever pB is unphysical and does exactly
        # nothing -- not a rounding difference -- everywhere else. The lift goes
        # on the already-clipped tB, so how far a dim pixel sits below vmin
        # cannot eat into the flag; green keeps the unlifted tB, so the marker
        # stays in red alone.
        raw_pb = np.asarray(data[1], dtype=np.float64)
        neg = np.where(np.isfinite(raw_pb), np.minimum(raw_pb, 0.0), 0.0)
        red = np.clip(ntb - gain * neg / span, 0.0, 1.0)

    mix = np.stack((red, 0.5 * (ntb + npb), npb), axis=-1)   # R, G, B
    return mix ** gamma


def _ratio_rgb(data, vmin, vmax, gamma, warm=PRATIO_WARM, cool=PRATIO_COOL,
               k=PRATIO_K, eps=PRATIO_EPS):
    """Render a two-plane frame for the 'pratio' selector: brightness from tB,
    color from the polarization ratio p = pB/tB.

    `data` is the (2, H, W) stack _extract_plane builds (plane 0 = tB, plane 1 =
    pB, or °pB in the ptm-d family); the result is an (H, W, 3) float array in
    [0, 1].

    The two quantities are kept strictly apart, which is the point of this
    palette and what separates it from 'pBtB':

        p    = clip(pB / (tB + eps*(vmax - vmin)), 0, 1)
        t    = p**k
        lum  = clip((tB - vmin)/(vmax - vmin), 0, 1)**gamma
        rgb  = lum * ((1 - t)*warm + t*cool)

    Chromaticity is a function of p alone and luminance a function of tB alone.
    Hue and saturation are both scale-invariant, so multiplying by `lum` cannot
    disturb the color, and the markers' matched luma means the color cannot
    disturb the brightness either: the two axes are orthogonal in the rendered
    image, not merely in intention.

    The one qualification is `eps`. The denominator is tB + eps*(vmax - vmin)
    rather than tB, so p is not exactly pB/tB and does carry a weak dependence
    on absolute brightness: at the default 0.01 a pixel at tB = vmax reads its
    true ratio 1% low, one at tB = vmax/10 reads 9% low, and a very faint one is
    pulled toward the warm marker. That is the point of the floor rather than a
    defect of it -- it is what stops noise setting the hue of a nearly-black
    pixel -- but the separation is exact only in the limit eps -> 0.

    Nothing can clip. Both markers lie inside the cube and `lum` is at most 1,
    so the product is too -- unlike a channel mix, where an over-range plane can
    push a channel past the ceiling and spill into the others.

    Nothing reaches white, by construction: the brightest a pixel gets is a
    marker color at luma 0.79. That is deliberate. In the 'pBtB' mix white means
    both "fully polarized" and "off the top of the brightness scale" at once,
    and the two cannot be told apart; here the palette never produces it, so
    white is free to mean over-range and nothing else.

    What it costs is peak luminance: the markers sit at 0.79 rather than 1.0, so
    the top of the scale is 79% of white. The mean comes out within a few per
    cent of the 'pBtB' render all the same, because only the handful of pixels
    near the ceiling ever reach the top.

    A negative pB -- which Thomson scattering forbids, see NEG_PB -- clips to
    p = 0 and lands on the warm marker, indistinguishable from genuinely
    unpolarized material. That is a deliberate simplification, not an oversight.
    `neg_pb` cannot help here either: it lifts the red channel, which meant
    something when red WAS tB, but under this palette red is part of a marker
    color and lifting it on an already-amber pixel is invisible. Flagging
    negatives here needs a color off the warm-cool line entirely. Until that
    exists, this path raises rather than pretending to flag them."""
    lo, hi = float(vmin), float(vmax)
    span = hi - lo
    tb = np.nan_to_num(np.asarray(data[0], dtype=np.float64),
                       nan=lo, posinf=hi, neginf=lo)
    pb = np.nan_to_num(np.asarray(data[1], dtype=np.float64),
                       nan=0.0, posinf=hi, neginf=0.0)
    # The denominator is floored at eps*span so a negative or vanishing tB
    # cannot flip or blow up the ratio. Those pixels render black regardless.
    p = np.clip(pb / (np.maximum(tb, 0.0) + eps * span), 0.0, 1.0)
    t = p ** float(k)
    lum = np.clip((tb - lo) / span, 0.0, 1.0) ** gamma
    c0 = np.asarray(warm, dtype=np.float64)
    c1 = np.asarray(cool, dtype=np.float64)
    return lum[..., None] * ((1.0 - t)[..., None] * c0 + t[..., None] * c1)


def render_frame(data, header, out_path: Path = None,
                 vmin: float = VMIN, vmax: float = VMAX, gamma: float = GAMMA,
                 cmap=cmap_punch, neg_pb=NEG_PB,
                 quality: int = JPEG_QUALITY, slug: str = SLUG,
                 draw_timestamp: bool = True, type_label=None,
                 month_abbr: bool = False,
                 draw_sun: bool = DRAW_SUN, sun_diam_deg: float = SUN_DIAM_DEG,
                 sun_color=SUN_COLOR,
                 stamp_pos: str = STAMP_POS, font_size: float = FONT_SIZE,
                 fontscale: float = 1.0, margin: int = MARGIN, logo=None,
                 logoheight: float = 4, logoscale=None, logomargin=None,
                 logogap=None, crop_inner: float = None,
                 crop_outer: float = None, plane=PLANE,
                 eps_power: float = EPS_POWER, eps0: float = EPS0,
                 constellations: bool = False, planet_labels: bool = False,
                 constellation_color=CONSTELLATION_COLOR,
                 constellation_max_elong: float = CONSTELLATION_MAX_ELONG,
                 planet_color=PLANET_COLOR, planet_bodies=PLANET_BODIES,
                 label_wfi: bool = LABEL_WFI, huebar=HUEBAR,
                 inner_dir=None, inner_scale: float = INNER_SCALE,
                 inner_glob: str = INNER_GLOB, inner_max_dt: float = None,
                 inner_cmap=INNER_CMAP, inner_filled=None, inner_layer=None,
                 max_valid: float = MAX_VALID,
                 min_image=None, peg_median_to: float = None):
    """Stretch, colormap, annotate one already-loaded frame; return the finished
    PIL RGB image and, when `out_path` is given, also write it as a JPEG. Pass
    out_path=None to render without saving (e.g. for show_frame / inline display).

    `cmap` is the matplotlib colormap applied after the vmin/vmax/gamma stretch:
    a Colormap object (or any callable mapping normalized [0,1] to RGBA), or the
    name of a registered matplotlib colormap as a string ('magma', 'viridis', ...).
    It defaults to the PUNCH colormap `cmap_punch`. Any inner-corona fill is
    rendered through `inner_cmap`, by default an R/B-swapped analog of this same
    colormap so it stays visually distinct.

    Under the mix plane `plane='pBtB'` there is no single stretched image for a
    colormap to act on: `data` arrives as a (2, H, W) stack and the color comes
    from the mix itself (R=tB, B=pB, G=their mean), with the gamma applied after
    the mixing -- see _mix_rgb. `cmap` and `inner_cmap` are both ignored on that
    path; `vmin`, `vmax` and `gamma` work exactly as they do elsewhere, one
    shared linear stretch feeding both channels. Any inner-corona fill is
    distinguished by swapping R and B of the mix instead of by a second colormap.

    `neg_pb` flags pixels whose pB has gone negative -- which Thomson scattering
    cannot produce, so they are pipeline artifacts rather than data -- by adding
    a gain x |pB| to the red channel alone, before the gamma. False (the
    default) is off, True uses NEG_PB_GAIN (3), and a number sets the gain. It
    belongs to the mix and raises under any other `plane`, there being no red
    channel to lift.

    `draw_timestamp` toggles the data-type/timestamp pair. `type_label` overrides
    the auto data-product label (the header TYPECODE/OBSCODE, e.g. "QAM") with an
    arbitrary string such as "QuickLook data". `month_abbr` writes the timestamp
    month as a 3-letter abbreviation, e.g. "2026-Aug-04" rather than "2026-08-04".

    `stamp_pos` picks the corner for the data-type/timestamp pair ('upper-right'
    or 'lower-right'). `font_size` is the base annotation font in pixels
    (default FONT_SIZE, ~37 px) and `fontscale` multiplies it, so the rendered
    text is `font_size * fontscale` px; either can be used, e.g. font_size=56 or
    fontscale=1.5 both restore the historical 56 px. `logo` is an optional path
    to a transparency-capable image overlaid in the lower-left corner (or a
    tuple/list of paths, laid out side-by-side), and `logoheight` its size in
    annotation line-heights (a matching tuple/list sizes each logo).

    `margin` is the inset in pixels of every annotation from the frame edge --
    slug, data-type/timestamp pair and logos alike -- and doubles as the gap
    between adjacent logos. It does not scale with `fontscale`, so at large font
    sizes the text sits proportionally closer to the edge. `logomargin`
    overrides it for the logos alone (their left and bottom inset, and the gap
    between them), and `logogap` overrides that again for the gap between
    adjacent logos alone. Each falls back to the one before it
    (logogap -> logomargin -> margin), so None (the default) on both keeps the
    logos and their spacing on `margin`.

    `logoscale` scales the logo the way `fontscale` scales the text: it stands in
    for `fontscale` in the logo's line-height, so logoscale=2.5 sizes the logo
    exactly as fontscale=2.5 with no logoscale would, whatever `fontscale` itself
    is. None (default) leaves the logo following `fontscale`. When `logo` is a
    tuple/list, `logoscale` may be a matching tuple/list, applied element-wise to
    the corresponding logos, e.g. logoscale=(2.5, 1.25) sizes the first logo as
    fontscale=2.5 would and the second as fontscale=1.25 would.

    `plane` is the polarization plane this frame was loaded from; for polarized
    products (anything carrying an OBSLAYR2 card) its label is appended to the
    data-type annotation, e.g. "PTM pB", "PTM °pB", or "PTM tB/pB" for the
    'pBtB' mix. Ignored for 2-D products. It must match the selector the frame
    was actually loaded under: 'pBtB' is what switches render_frame onto the
    channel-mixing path, so a two-plane frame rendered under any other selector
    will not get there.

    `eps_power`/`eps0` apply a radial scaling in linear units before the stretch:
    each pixel is multiplied by (eps/eps0)**eps_power, where eps is its elongation
    (angular distance from the Sun in the image plane, deg) and eps0 the datum
    elongation (default 10 deg). eps_power=0 (the default) disables it.

    `crop_inner`, if given, is a radius in SOURCE pixels (native FITS resolution,
    before the downsample) around the frame center; everything inside it is
    blacked out -- or, when `inner_dir` composites an inner-corona source, handed
    over to that source wherever it reaches (see below), leaving only its
    uncovered remainder black. The Sun disk is drawn afterward, so it stays
    visible through the crop. None disables it.

    `crop_outer` is the complementary crop: a radius in the same SOURCE pixels
    around the frame center, outside of which everything is blacked out (trimming
    the outer field of view). It combines with `crop_inner` to leave an annulus.
    The Sun disk is likewise drawn afterward. None disables it.

    `constellations` overlays the IAU constellation stick figures, and
    `planet_labels` marks the solar-system bodies in `planet_bodies` with a text
    label; both are off by default and are projected through the mosaic's
    celestial WCS. `constellation_color`/`planet_color` set their RGB. The
    constellation lines are clipped to within `constellation_max_elong` degrees
    of the Sun (vertices beyond it dropped, crossing segments truncated at it).

    `huebar` draws a key to the 'pratio' palette in the black lower-right
    margin: a bar of the rendered colors from 0% to 100% polarization, ticked
    every ten per cent and captioned HUEBAR_LABEL. It reads
    the palette constants, so it stays correct if PRATIO_WARM/COOL or PRATIO_K
    are retuned, and its geometry is in annotation line-heights, so it follows
    `fontscale`.

    It is tri-state. None, the default, is automatic: the key appears under
    plane='pratio' and nowhere else, that palette's colors being the only ones a
    one-dimensional bar describes. True asks for it explicitly and raises under
    any other plane -- under 'pBtB' hue does encode the ratio, but not along a
    path of constant luminance, so a bar there would claim a correspondence the
    image does not have, and under a scalar plane there is no ratio at all.
    False suppresses it, which is what a render meant to match an older frame
    wants. See _draw_huebar.

    `inner_dir`, if given, composites the inner corona from a second, narrower-field
    source -- CCOR (GOES-19), processed PUNCH/NFI, LASCO, anything with a usable
    WCS: the nearest-in-time frame in that directory is reprojected onto this grid,
    and each output pixel takes the PUNCH value where PUNCH is valid (>0) and the
    source value where the source covers it and PUNCH does not -- filling the
    central hole. That validity-driven seam applies only when `crop_inner` is
    absent; with a crop the seam is the crop circle itself (see below). The composite is photometric (before the stretch), so
    `inner_scale` multiplies the source's MSB values (=B-sun; 1.0 is physical) to
    tame the much brighter inner corona under the shared stretch -- and to correct
    a source that is not on the B-sun scale to begin with. It is applied as the
    source is read, and `max_valid` -- the same ceiling load_frame put on the main
    image -- is then applied to the scaled values, so a source pixel over the
    ceiling arrives as NaN and reads as missing rather than as a hot spot. The fill is rendered
    through a blue analog of the PUNCH colormap so it reads as a distinct dataset.
    `inner_glob` selects the files and `inner_max_dt` (minutes) caps how far in time
    a match may be (None = no cap).

    `crop_inner`, when given, becomes the ENTIRE boundary between the two
    datasets: it doubles as an outer radius on the source, which owns every pixel
    it reaches inside the circle and none outside it. PUNCH is being cropped away
    inside there anyway, so the source takes over completely rather than only
    where PUNCH is missing -- otherwise the ragged "lemon"-shaped invalid region
    at the center of a WFI composite cuts a visible edge across the inner data.
    Bounding the source at the same radius makes the seam purely geometric and
    identical in every frame, so pixels near it cannot flip between the two
    sources as PUNCH validity comes and goes from frame to frame. Without
    `crop_inner` the seam follows PUNCH validity as described above.

    `inner_filled` is for callers that have already composited the source into
    `data` themselves (render_sequence does this for `inner_filt`): pass the
    boolean mask of source pixels and the composite step is skipped, the mask
    being used only to color and crop. Normally left None.

    `inner_layer` is the other way in: a (values, valid) pair already resampled
    onto this grid and already persistence-filtered, which render_sequence hands
    over when `inner_mode` gives the inner corona a filter of its own. It merges
    here, after `min_image` and the median peg, so the source keeps the
    photometry it was read with -- the same point in the pipeline an unfiltered
    composite lands at. It takes precedence over `inner_dir`.

    `inner_cmap` colors the fill, and takes the same forms as `cmap` -- a Colormap
    object or a name like 'magma'. The default (None) is the blue analog of the
    render colormap: the same luminance ramp with R and B swapped, so the fill
    reads as a distinct dataset at a glance. Pass `cmap_punch` (or whatever `cmap`
    is) to render the fill in the same colors as the surrounding PUNCH field, for
    a seamless composite rather than a visibly separate one.

    `min_image`, if given, is a path to a static per-pixel floor image (e.g. a
    per-pixel percentile background) subtracted from the frame in linear units
    before anything else, to remove the F-corona / stray-light / pedestal. It is
    resampled to the frame if their grids differ; NaN frame pixels stay invalid,
    and pixels where the floor is a large invalid-marker go negative and hence
    dark. Subtraction precedes the inner composite, so the fill is unaffected.

    `peg_median_to`, if given, is a target median (in the same linear units,
    typically a reference frame's median after F-corona removal): the frame's own
    median is measured after `min_image` subtraction and a scalar offset is added
    so the frame's median lands on that target, holding the overall level steady
    from frame to frame. RenderPUNCH computes this target from `peg_median_frame`."""
    cmap = _as_cmap(cmap)

    # Tri-state: None draws the key under the one plane it describes, True
    # demands it and refuses the rest, False suppresses it.
    if huebar is None:
        huebar = str(plane).lower() == 'pratio'
    elif huebar and str(plane).lower() != 'pratio':
        raise ValueError(
            "huebar draws the 'pratio' hue key: a bar of constant luminance "
            "running from the unpolarized marker to the fully polarized one. "
            f"plane={plane!r} does not render color that way -- under 'pBtB' "
            "hue carries the ratio but luminance moves with it, and under a "
            "scalar plane there is no ratio at all -- so the bar would be a "
            "key to nothing. Use plane='pratio', or leave huebar=None, which "
            "draws the key there and only there")

    if min_image is not None:
        data = data - _min_image_for(min_image, data.shape[-2:])

    if peg_median_to is not None:
        # Shift the whole frame by a scalar so its median matches the reference,
        # removing frame-to-frame level flicker. Measured on valid pixels only,
        # and per channel under a mix plane: the channels are different
        # quantities sitting at different levels, so one pooled median -- and one
        # pooled offset -- would peg neither of them. A channel with no valid
        # median at all is left where it is.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN slices
            cur = np.nanmedian(data, axis=(-2, -1))
        # The offset is taken in the frame's own dtype, so a float32 frame is
        # shifted by a float32 amount and the result is bit-for-bit what the
        # scalar form `data + (peg_median_to - cur)` always gave.
        tgt = np.asarray(peg_median_to, dtype=cur.dtype)
        off = np.where(np.isfinite(cur), tgt - cur, cur.dtype.type(0))
        data = data + off.reshape(off.shape + (1, 1))

    # `inner_filled` arrives already set when render_sequence composited before
    # filtering (inner_filt); the values are then in `data` already and only the
    # mask is needed, for the fill colormap and the crop.
    if inner_layer is not None:
        # render_sequence ran the inner corona through its own persistence
        # filter and handed the result over ready to merge.
        data, inner_filled = _merge_inner(data, header, inner_layer[0],
                                          inner_layer[1], crop_inner)
    elif inner_dir is not None and inner_filled is None:
        data, inner_filled = _apply_inner(data, header, inner_dir, inner_scale,
                                          inner_glob, inner_max_dt, crop_inner,
                                          max_valid=max_valid)

    if eps_power:
        # Radial (elongation) scaling in linear B-sun units, on the unflipped
        # grid so the WCS-derived elongation map lines up with the data.
        data = data * _elongation_scale(data.shape[-2:], header,
                                        eps_power, eps0)

    # FITS row 0 is the bottom of the image (origin='lower'), but
    # PIL.Image.fromarray treats row 0 as the top -- flip so the rendered
    # JPEG isn't upside down. Flip the ROW axis by name, not np.flipud: under a
    # mix plane rows are axis -2 and flipud would turn the channels over.
    data = np.flip(data, axis=-2)
    if inner_filled is not None:
        inner_filled = np.flipud(inner_filled)

    if _is_mix_plane(plane):
        # These build the RGB themselves rather than stretching one image and
        # handing it to a colormap, so `normed` stays None as the marker that
        # there is no such image.
        if plane.lower() == 'pratio':
            if _neg_pb_gain(neg_pb):
                raise ValueError(
                    "neg_pb lifts the red channel, which flags a negative pB "
                    "under plane='pBtB' because red carries tB there. Under "
                    "plane='pratio' red is part of a marker color and the lift "
                    "would be invisible, so negative pB clips to p=0 and reads "
                    "as unpolarized. Use plane='pBtB' to flag it")
            rgbf, normed = _ratio_rgb(data, vmin, vmax, gamma), None
        else:
            rgbf, normed = _mix_rgb(data, vmin, vmax, gamma, neg_pb), None
    else:
        if _neg_pb_gain(neg_pb):
            # Refuse rather than ignore: a diagnostic silently switched off is
            # worse than no diagnostic, since the clean render looks like a
            # clean result.
            raise ValueError(
                f"neg_pb flags negative pB in the red channel of the 'pBtB' "
                f"color mix, and plane={plane!r} has no such channel -- it "
                f"renders one plane through a colormap. Use plane='pBtB', or "
                f"leave neg_pb off")
        norm = mcolors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax, clip=True)
        normed = norm(np.nan_to_num(data, nan=vmin))
        rgbf = cmap(normed)[..., :3]
    rgb = (rgbf * 255).astype(np.uint8)

    if inner_filled is not None:
        # Render the inner-corona fill through its own colormap so it reads as a
        # distinct dataset. The default is a blue analog of the render colormap:
        # same luminance ramp, R/B swapped.
        if normed is None:
            # Mix plane: no single stretched image for a colormap to take, so
            # swap R and B of the mix itself -- the same gesture, one step later.
            # The source is unpolarized and fills both channels alike, so the
            # swap is a no-op on its own values and the fill reads neutral; it
            # bites only on a genuinely two-channel layer.
            fill = (rgbf[..., ::-1] * 255).astype(np.uint8)
        elif inner_cmap is None:
            fill = (cmap(normed)[..., [2, 1, 0]] * 255).astype(np.uint8)
        else:
            fill = (_as_cmap(inner_cmap)(normed)[..., :3] * 255).astype(np.uint8)
        rgb[inner_filled] = fill[inner_filled]

    if crop_inner is not None:
        # Black out the central disk -- except inner-corona-filled pixels, which
        # the crop is meant to reveal. With an inner composite the disk is the
        # source's territory, so what stays black is only where it doesn't reach.
        crop_mask = _crop_disk(rgb.shape, header, crop_inner)
        if inner_filled is not None:
            crop_mask = crop_mask & ~inner_filled
        rgb[crop_mask] = 0

    if crop_outer is not None:
        # Complementary crop: same source-pixel radius, but black out everything
        # OUTSIDE the disk (trim the outer FOV).
        crop_mask = ~_crop_disk(rgb.shape, header, crop_outer)
        rgb[crop_mask] = 0

    if draw_sun:
        # Drawn last -- after the flip (centered, so the flip is a no-op for it)
        # and after any crop, so the reference disk stays visible even when the
        # inner region is blacked out.
        rgb = _draw_sun(rgb, header, sun_diam_deg, sun_color)

    if draw_timestamp:
        if type_label is None:
            # Auto data-product label from the header (e.g. "QAM"), with the
            # polarization plane appended for polarized products. The test is
            # OBSLAYR2, not NAXIS: the frame reaching here has already been
            # reduced to its plane(s) and _flatten_wcs_header reset NAXIS to 2
            # on the way, so NAXIS==3 was never true and the plane never got
            # named. OBSLAYR2 is PUNCH metadata rather than WCS, so it survives
            # the flatten, and only the polarized products carry it.
            type_str = f"{header.get('TYPECODE', '')}{header.get('OBSCODE', '')}"
            if 'OBSLAYR2' in header:
                type_str = f"{type_str} {_plane_label(plane, header)}"
        else:
            type_str = type_label            # caller-supplied product label
        date_fmt = ('%Y-%b-%d %H:%M UT' if month_abbr else '%Y-%m-%d %H:%M UT')
        date_str = datetime.strptime(header['DATE-OBS'], '%Y-%m-%dT%H:%M:%S.%f') \
                       .strftime(date_fmt)
    else:
        type_str = ""
        date_str = ""
    img = Image.fromarray(rgb)
    if constellations or planet_labels:
        # Both overlays share one celestial WCS scaled to the render grid.
        wcel = _celestial_render_wcs(header, img.height)
        if constellations:
            # Clip the lines at the outer-crop boundary when one is set, rather
            # than only at the data edge: crop_outer is a native-pixel radius and
            # the ARC projection makes elongation linear in radius, so |CDELT2|
            # (native deg/px, the same basis _draw_constellations uses) converts
            # it to degrees. Take the tighter of that and constellation_max_elong,
            # so lines never extend past the cropped field onto black.
            max_elong = constellation_max_elong
            if crop_outer is not None:
                max_elong = min(max_elong, crop_outer * abs(header['CDELT2']))
            _draw_constellations(img, wcel, header, constellation_color,
                                 width=max(1, round(img.height / 1024)),
                                 max_elong=max_elong)
        if planet_labels:
            eff = font_size * fontscale
            pfont = ImageFont.truetype(_FONT_PATH, max(8, int(round(eff * 0.7))))
            _draw_planet_labels(img, wcel, header, planet_bodies, planet_color,
                                pfont, marker_r=max(3, int(round(eff * 0.35))))

    if label_wfi:
        # Same font scaling as the slug, so the two read as one annotation layer.
        _draw_wfi_labels(img, header,
                         ImageFont.truetype(_FONT_PATH,
                                            max(8, int(round(font_size * fontscale)))))

    # `logoscale`, when given, stands in for `fontscale` in the logo's own
    # line-height, so the logo scales independently of the annotation text.
    if logoscale is None:
        logo_font_size = None
    elif isinstance(logoscale, (tuple, list)):
        logo_font_size = [font_size * s for s in logoscale]
    else:
        logo_font_size = font_size * logoscale
    img = _annotate(img, type_str, date_str, slug,
                    font_size=font_size * fontscale, margin=margin,
                    stamp_pos=stamp_pos, logo=logo, logoheight=logoheight,
                    logo_font_size=logo_font_size, logomargin=logomargin,
                    logogap=logogap, huebar=huebar)
    if out_path is not None:
        img.save(out_path, quality=quality)
    return img                               # the finished PIL RGB image


def render_to_jpeg(fits_path: Path, out_path: Path, **kw):
    """Render a single PUNCH FITS mosaic to a JPEG, with no persistence."""
    plane = kw.pop('plane', PLANE)
    data, header = load_frame(fits_path,
                              out_size=kw.pop('out_size', OUT_SIZE),
                              min_valid=kw.pop('min_valid', MIN_VALID),
                              max_valid=kw.get('max_valid', MAX_VALID),
                              plane=plane,
                              medfilter=kw.pop('medfilter', MEDFILTER),
                              mask_wfi=kw.pop('mask_wfi', MASK_WFI))
    render_frame(data, header, out_path, plane=plane, **kw)


def _combine_rank(stack, m: int, n: int):
    """Pixelwise m'th-smallest value across the leading axis of `stack`, with
    non-finite values treated as missing. m is indexed against a full window of
    `n` frames: m=0 is the smallest, m=n-1 the largest, m=(n-1)//2 the median.

    Pixels differ in how many valid samples k they actually have -- frames drop
    out individually, sub-threshold values are demoted to NaN at load, and the
    window is short at the ends of the sequence -- so a literal index m would
    run off the end of the valid data whenever k <= m. Instead m is read as the
    quantile m/(n-1) and applied to the k values that exist. That keeps the
    meaning of m fixed no matter how much data is missing: 0 stays the min, n-1
    stays the max, the middle stays the median.

    A pixel with no valid samples at all has no rank value and comes back NaN;
    the caller decides whether to zero those gaps or hold across them."""
    k = np.isfinite(stack).sum(axis=0)

    # Sort with missing values pushed to the high end, so the first k entries
    # along the axis are exactly the valid samples in ascending order.
    ordered = np.sort(np.where(np.isfinite(stack), stack, np.inf), axis=0)

    q = m / (n - 1) if n > 1 else 0.0
    idx = np.rint(q * np.maximum(k - 1, 0)).astype(np.intp)
    out = np.take_along_axis(ordered, idx[np.newaxis], axis=0)[0]
    return np.where(k > 0, out, np.nan)


class _InnerPersist:
    """Persistence-of-vision filter for the inner-corona layer, run independently
    of the main image's.

    `loader(j)` returns output frame j's inner layer as (values, valid), or None
    where no source frame was close enough in time.  Those values arrive already
    resampled onto the PUNCH render grid, which is what makes this cheap: from
    there on the layer is an ordinary array in the main image plane, and
    `_combine_rank` and the z-filter apply to it unchanged.

    `frame(i)` returns the filtered (values, valid) for output frame i, or None
    when nothing in its window had a source.  Call it once per output frame with
    increasing i; the causal modes ('exponential', 'persistent-rank') prime
    themselves on the first call by walking their own lead-in, so the caller's
    `start` need not know this filter's reach.

    Missing data is carried as NaN, exactly as for the main image, so a frame
    with no source contributes nothing to a rank window rather than dragging it
    toward zero, and `valid` is unioned across the window.  Unlike the main
    image's filter, a gap is never flushed to 0: NaN here means "no inner
    corona", which the composite leaves to PUNCH, whereas 0 would paint it
    black over the top of perfectly good data."""

    _MODES = ('none', 'exponential', 'rank', 'persistent-rank')

    def __init__(self, mode, epsilon, n, m, kappa, loader, nfiles):
        if mode not in self._MODES:
            raise ValueError(f"inner_mode must be one of {self._MODES}; "
                             f"got {mode!r}")
        n, m = int(n), int(m)
        if mode in ('rank', 'persistent-rank'):
            if n % 2 == 0:
                n += 1
                print(f"inner_n_frames must be odd for a centered window; "
                      f"using n={n}")
            if not 0 <= m < n:
                raise ValueError(f"inner_m_rank must satisfy 0 <= m < n; "
                                 f"got m={m}, n={n}")
        self.mode = mode
        self.epsilon, self.kappa = float(epsilon), float(kappa)
        self.n, self.m = n, m
        self._load, self._nfiles = loader, nfiles
        self._cache = {}        # index -> (values, valid) or None
        self._state = None      # 'exponential' blend / 'persistent-rank' z-state
        self._mask = None       # inner-filled mask carried with that state
        self._primed = False

    def _layer(self, j):
        if j not in self._cache:
            self._cache[j] = self._load(j)
        return self._cache[j]

    def _drop_before(self, lo):
        for j in [j for j in self._cache if j < lo]:
            del self._cache[j]

    @staticmethod
    def _blend(prev, new, w):
        """One IIR step: hold `prev` wherever `new` is missing, and take `new`
        outright wherever `prev` has nothing to blend it with."""
        if prev is None:
            return new
        return np.where(np.isfinite(new),
                        np.where(np.isfinite(prev), prev * (1 - w) + new * w, new),
                        prev)

    def _advance(self, i):
        """Update state for output frame i and return its (values, valid)."""
        if self.mode == 'none':
            return self._layer(i)

        if self.mode == 'exponential':
            lay = self._layer(i)
            self._drop_before(i)
            if lay is not None:
                self._state = self._blend(self._state, lay[0], self.epsilon)
                self._mask = _mask_or((self._mask, lay[1]))
            return None if self._state is None else (self._state, self._mask)

        # Centered rank window, the same shape of window the main image uses.
        half = self.n // 2
        lo, hi = max(0, i - half), min(self._nfiles - 1, i + half)
        layers = [self._layer(j) for j in range(lo, hi + 1)]
        self._drop_before(lo)
        present = [l for l in layers if l is not None]
        if not present:
            # Nothing in the window had a source at all. 'persistent-rank' holds
            # its last good value across the gap; plain 'rank' simply has none.
            if self.mode == 'persistent-rank' and self._state is not None:
                return self._state, self._mask
            return None

        blank = np.full(present[0][0].shape, np.nan, np.float32)
        ranked = _combine_rank(
            np.stack([blank if l is None else l[0] for l in layers]),
            self.m, self.n)
        win_mask = _mask_or(l[1] for l in layers if l is not None)

        if self.mode == 'rank':
            return ranked, win_mask

        self._state = self._blend(self._state, ranked, self.kappa)
        if win_mask is not None:
            self._mask = (win_mask if self._mask is None else
                          np.where(np.isfinite(ranked), win_mask, self._mask))
        return self._state, self._mask

    def frame(self, i):
        """Filtered inner layer for output frame i, or None when its window held
        no source at all."""
        if not self._primed:
            self._primed = True
            if self.mode in ('exponential', 'persistent-rank'):
                for j in range(max(0, i - max(0, self.n - 1)), i):
                    self._advance(j)
        return self._advance(i)


def save_fits(data, header, out_path: Path):
    """Write one persistent frame to a FITS file in the same 1=image-HDU layout
    that load_frame reads back, preserving orientation (no flip) and the linear
    B-sun units. `data` is the downsampled OUT_SIZE array, so NAXIS and the WCS
    scale/reference pixel are rewritten to match the smaller grid; the rest of
    the original header (DATE-OBS, TYPECODE, ...) is carried through unchanged so
    the file stays self-describing and re-renders identically.

    A mix-plane frame is a (nchan, H, W) stack and is written as one, with
    astropy taking NAXIS3 from the array. Only the spatial geometry is rewritten;
    the channel axis carries no WCS, _flatten_wcs_header having dropped the
    STOKES axis at the read. load_frame reads such a file back under the same
    mix selector without complaint, but it is an intermediate, not a data
    product: nothing in its header says which planes the channels are."""
    hdr = header.copy()
    h, w = data.shape[-2:]
    factor = header['NAXIS2'] / h                 # 4096 -> OUT_SIZE, usually 2
    hdr['NAXIS1'], hdr['NAXIS2'] = w, h
    for k in ('CDELT1', 'CDELT2'):                # bigger pixels cover more sky
        if k in hdr:
            hdr[k] = hdr[k] * factor
    for k in ('CRPIX1', 'CRPIX2'):                # 1-indexed FITS convention
        if k in hdr:
            hdr[k] = (hdr[k] - 0.5) / factor + 0.5
    out_path.parent.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(data.astype(np.float32), hdr)]
                 ).writeto(out_path, overwrite=True)


def render_sequence(files, out_dir: Path, mode: str = PERSIST_MODE,
                    epsilon: float = EPSILON, n: int = N_FRAMES,
                    m: int = M_RANK, kappa: float = KAPPA,
                    fits_dir: Path = None, name: str = '{stem}.jpg',
                    inner_filt: bool = False,
                    inner_mode: str = INNER_PERSIST_MODE,
                    inner_epsilon=INNER_EPSILON, inner_n_frames=INNER_N_FRAMES,
                    inner_m_rank=INNER_M_RANK, inner_kappa=INNER_KAPPA,
                    inner_medfilter=INNER_MEDFILTER,
                    start: int = 0, **kw):
    """Render a time-ordered sequence of PUNCH FITS mosaics to JPEGs in
    `out_dir`, applying the selected persistence-of-vision filter across frames.

      'none'            -- each frame on its own.
      'exponential'     -- causal IIR blend, weight `epsilon` on the incoming
                           frame. Smoothly-decaying tails; one bright frame
                           (cosmic ray, star) bleeds into every frame after it.
      'rank'            -- pixelwise m'th-smallest value over `n` frames
                           CENTERED on the frame being rendered:
                           [i-n//2, i+n//2]. Symmetric, so features are not
                           shifted in time the way a trailing window shifts
                           them late. m selects the behaviour: m=0 (min)
                           strips anything that isn't present in every frame,
                           the middle (median) rejects transients shorter than
                           half the window, m=n-1 (max) keeps the brightest
                           value any frame saw and so accumulates trails.
                           Pixels with no valid data in the window render as 0.
      'persistent-rank' -- that same centered rank filter, followed by a
                           z-filter of weight `kappa` over the resulting stream:

                               s[i] = (1-kappa)*s[i-1] + kappa*r[i]

                           evaluated only where r[i] is finite; where it is NaN
                           (the pixel is missing throughout its whole window)
                           the state is held, so coverage gaps keep showing
                           their last good value instead of blinking to zero.
                           kappa=1 is pure gap-filling with no temporal
                           smoothing; smaller kappa also smooths and lengthens
                           the hold.

    Pixels that are non-finite, or below MIN_VALID, are treated as missing
    throughout. Near the ends of the sequence the window is clipped to the
    frames that exist, so it is shorter and one-sided there.

    Any render_frame keyword (vmin/vmax/gamma, slug, font_size/fontscale,
    eps_power, …) passes through **kw to every frame; e.g. font_size sets the
    annotation font in pixels. For 3-D polarized products (PTM/PAM), pass
    `plane=` the same way to choose which plane is loaded for every frame; see
    render_frame and load_frame.

    Output JPEGs are named with the `name` template, formatted per frame with
    `i` (0-based index) and `stem` (input filename stem); the default
    '{stem}.jpg' names each output after its input.

    `inner_filt` moves the inner-corona composite (see render_frame's
    `inner_dir`) to the front of the pipeline: each frame is composited as it is
    loaded, so the inner corona goes through the persistence filter along with
    the rest of the frame instead of being pasted onto the already-filtered
    result. Default False keeps the composite at render time. It has no effect
    unless `inner_dir` is also given, and none in mode 'none', where there is no
    filter to be ahead of. Note that with it on the source values are ordinary
    data from that point forward: `min_image` subtraction, median pegging, and
    any `fits_dir` dump all see them.

    `crop_inner` migrates with the composite. The disk's handover to the source
    -- and the matching outer bound on the source, which makes the crop circle the
    whole seam between the two datasets -- is applied at load, and the remainder
    the source does not reach is marked missing there too, so PUNCH pixels bound
    for the crop never enter the filter (in 'persistent-rank' they would otherwise
    be held across gaps). The
    inner-filled mask handed to render_frame for coloring and cropping likewise
    follows the filter rather than the center frame alone: it is the union over
    the window, held in 'persistent-rank' wherever the z-filter holds its state.

    `inner_mode` is the alternative to `inner_filt`: rather than merging the
    source into the main image so that one filter handles both, it keeps the
    inner corona a separate layer the whole way through and gives it a
    persistence filter of its own. It takes the same four modes, and the
    companion knobs `inner_epsilon`, `inner_n_frames`, `inner_m_rank`,
    `inner_kappa` and `inner_medfilter` default to INHERIT, meaning they take
    this call's main-image values -- so only the ones that differ need naming.
    None (the default) leaves the inner corona unfiltered. It requires
    `inner_dir`, and setting it alongside `inner_filt` raises: the two are
    contradictory accounts of where the composite belongs.

    Because that layer merges at render time rather than at load, its values
    never pass through `min_image` subtraction or median pegging, and a
    `fits_dir` dump holds the main image alone -- in both respects matching what
    an unfiltered composite does today, and differing from `inner_filt`. Its
    window runs over output frame slots rather than unique source files: the
    source keeps its own cadence, so one source frame can occupy several slots
    of a window and is weighted accordingly.

    If `fits_dir` is given, each persistent frame is also written there as a
    FITS file (linear B-sun, downsampled, unflipped) via save_fits, one per
    input file, so the filtered stream can be recombined photometrically
    later. Default None leaves the original JPEG-only behaviour untouched.

    `start` is the index of the first frame to write; earlier frames are skipped.
    To make that frame identical to a full run, processing backs up by the
    filter's reach first -- n-1 frames for the rank/exponential modes (0 for
    'none') -- and runs those lead-in frames to prime the causal state without
    writing them. Output indices (and `name`) are unchanged, so frame `start` is
    numbered and filtered exactly as if every prior frame had been rendered.
    """
    if mode not in ('none', 'exponential', 'rank', 'persistent-rank'):
        raise ValueError(f"unknown persistence mode {mode!r}")

    files = list(files)
    out_paths = [out_dir / name.format(i=i, stem=f.stem)
                 for i, f in enumerate(files)]
    load_kw = {'out_size': kw.pop('out_size', OUT_SIZE),
               'min_valid': kw.pop('min_valid', MIN_VALID),
               'max_valid': kw.get('max_valid', MAX_VALID),
               'plane': kw.pop('plane', PLANE),
               'medfilter': kw.pop('medfilter', MEDFILTER),
               'mask_wfi': kw.pop('mask_wfi', MASK_WFI)}
    if fits_dir is not None:
        fits_dir.mkdir(exist_ok=True)

    # inner_filt: pull the composite forward, out of render_frame and into the
    # load, so the filter sees the inner corona too. The inner_* knobs move with
    # it; inner_cmap stays behind in kw, since coloring is still render_frame's.
    inner_kw = None
    if inner_filt and kw.get('inner_dir') is not None:
        inner_kw = {'inner_dir':    kw.pop('inner_dir'),
                    'inner_scale':  kw.pop('inner_scale', INNER_SCALE),
                    'inner_glob':   kw.pop('inner_glob', INNER_GLOB),
                    'inner_max_dt': kw.pop('inner_max_dt', None),
                    'crop_inner':   kw.get('crop_inner'),
                    'crop_knockout': True,
                    'max_valid':    kw.get('max_valid', MAX_VALID)}

    # Independent persistence for the inner-corona layer: the source stays a
    # separate array through the whole sequence and merges only at render time.
    # The inner_* knobs are consumed here -- inner_cmap stays behind in kw, since
    # the coloring is still render_frame's job -- so that render_frame cannot
    # fall back to compositing an unfiltered source on a frame whose window
    # happened to find none.
    inner_persist = None
    if inner_mode is not None:
        if inner_filt:
            raise ValueError(
                "inner_filt and inner_mode are mutually exclusive: inner_filt "
                "merges the source into the main image so the main filter "
                "handles it, while inner_mode keeps it a separate layer with a "
                "filter of its own")
        if kw.get('inner_dir') is None:
            raise ValueError("inner_mode needs inner_dir; there is no inner "
                             "corona to filter without a source directory")
        i_dir = kw.pop('inner_dir')
        i_glob = kw.pop('inner_glob', INNER_GLOB)
        i_scale = kw.pop('inner_scale', INNER_SCALE)
        i_max_dt = kw.pop('inner_max_dt', None)
        i_ceiling = kw.get('max_valid', MAX_VALID)
        i_shape = (load_kw['out_size'],) * 2
        i_spec = _medfilter_spec(_inherit(inner_medfilter, load_kw['medfilter']))

        def _inner_loader(j):
            """Output frame j's inner layer, resampled onto the render grid."""
            comp = _composite_inner(fits.getheader(files[j], 1), i_shape,
                                    i_dir, i_glob, i_max_dt,
                                    inner_scale=i_scale, max_valid=i_ceiling)
            if comp is None:
                return None
            vals, valid = comp
            if i_spec is not None:
                vals = _percentile_filter_nan(vals, *i_spec)
            return vals, valid

        inner_persist = _InnerPersist(inner_mode,
                                      _inherit(inner_epsilon, epsilon),
                                      _inherit(inner_n_frames, n),
                                      _inherit(inner_m_rank, m),
                                      _inherit(inner_kappa, kappa),
                                      _inner_loader, len(files))

    def _load(path):
        """load_frame, plus the inner composite when inner_filt moved it here.
        Returns (data, header, filled) with filled None unless it composited."""
        data, header = load_frame(path, **load_kw)
        if inner_kw is None:
            return data, header, None
        data, filled = _apply_inner(data, header, **inner_kw)
        return data, header, filled

    if mode in ('none', 'exponential'):
        # 'none' is frame-local; 'exponential' carries a causal state, so prime it
        # over n-1 lead-in frames before `start` (clamped to the sequence start).
        lead = 0 if mode == 'none' else max(0, n - 1)
        proc_start = max(0, start - lead)
        last = None
        mask_state = None
        for i in tqdm(range(proc_start, len(files))):
            f, out_path = files[i], out_paths[i]
            data, header, filled = _load(f)
            if mode == 'exponential':
                # The blend carries every earlier frame forward, so the mask does
                # too: once a pixel has shown the source it keeps counting as fill.
                mask_state = _mask_or((mask_state, filled))
                filled = mask_state
                data = (np.where(np.isfinite(data), data, 0.0) if last is None else
                        np.where(np.isfinite(data),
                                 last * (1 - epsilon) + data * epsilon, last))
                last = data
            inner_layer = (inner_persist.frame(i)
                           if inner_persist is not None else None)
            if i < start:
                continue                  # lead-in: prime the state, write nothing
            if fits_dir is not None:
                save_fits(data, header, fits_dir / (f.stem + '.fits'))
            render_frame(data, header, out_path, plane=load_kw['plane'],
                         inner_filled=filled, inner_layer=inner_layer, **kw)
        return

    # Centered rank filter. The window for frame i spans [i-h, i+h], so this is
    # non-causal -- rendering frame i requires frames that come after it. Walk
    # forward keeping a cache of the frames currently in the window; each file
    # is read exactly once and dropped as soon as it falls off the trailing
    # edge, so peak memory is n downsampled frames, not the whole sequence.
    if n % 2 == 0:
        n += 1
        print(f"N_FRAMES must be odd for a centered window; using n={n}")
    if not 0 <= m < n:
        raise ValueError(f"M_RANK must satisfy 0 <= m < n; got m={m}, n={n}")
    h = n // 2
    # Back up by the filter's reach (n-1) so `start` primes on the same history a
    # full run would have given it, then clamp to the sequence start.
    proc_start = max(0, start - (n - 1))
    cache = {}      # index -> (data, header, inner-filled mask or None)
    state = None    # 'persistent-rank' z-filter state
    mask_state = None   # inner-filled mask alongside that state

    for i in tqdm(range(proc_start, len(files))):
        out_path = out_paths[i]
        lo, hi = max(0, i - h), min(len(files) - 1, i + h)
        for j in range(lo, hi + 1):
            if j not in cache:
                cache[j] = _load(files[j])
        for j in [j for j in cache if j < lo]:
            del cache[j]

        ranked = _combine_rank(
            np.stack([cache[j][0] for j in range(lo, hi + 1)]), m, n)

        # The mask travels with the values: union over the window, and in
        # 'persistent-rank' held wherever the z-filter holds its own state, so
        # coloring and cropping describe the pixels the filter actually produced
        # rather than just the center frame's own composite.
        win_mask = _mask_or(cache[j][2] for j in range(lo, hi + 1))

        if mode == 'rank':
            data = np.nan_to_num(ranked, nan=0.0)
            filled = win_mask
        else:
            # Seed from the first frame; pixels already in a gap at the very
            # start have nothing to hold, so they start at zero.
            if state is None:
                state = np.nan_to_num(ranked, nan=0.0)
                mask_state = win_mask
            else:
                state = np.where(np.isfinite(ranked),
                                 state * (1 - kappa) + ranked * kappa, state)
                if win_mask is not None:
                    mask_state = (win_mask if mask_state is None else
                                  np.where(np.isfinite(ranked), win_mask, mask_state))
            data = state
            filled = mask_state

        inner_layer = (inner_persist.frame(i)
                       if inner_persist is not None else None)

        if i < start:
            continue                      # lead-in: prime the state, write nothing
        if fits_dir is not None:
            save_fits(data, cache[i][1], fits_dir / (files[i].stem + '.fits'))
        render_frame(data, cache[i][1], out_path, plane=load_kw['plane'],
                     inner_filled=filled, inner_layer=inner_layer, **kw)


# --------------------------------------------------------------------------- #
# Top-level driver
# --------------------------------------------------------------------------- #

def RenderPUNCH(in_dir, out_dir, *,
                glob_pat: str = '*.fits',
                name: str = 'frame-{i:05d}.jpg',
                plane=PLANE,
                vmin: float = VMIN, vmax: float = VMAX, gamma: float = GAMMA,
                cmap=cmap_punch, neg_pb=NEG_PB,
                min_valid: float = MIN_VALID, max_valid: float = MAX_VALID,
                medfilter=MEDFILTER,
                mask_wfi=MASK_WFI,
                out_size: int = OUT_SIZE, quality: int = JPEG_QUALITY,
                slug: str = SLUG, draw_timestamp: bool = True,
                type_label=None, month_abbr: bool = False,
                draw_sun: bool = DRAW_SUN, sun_diam_deg: float = SUN_DIAM_DEG,
                sun_color=SUN_COLOR,
                stamp_pos: str = STAMP_POS, fontscale: float = 1.0,
                margin: int = MARGIN, logo=None,
                logoheight: float = 4, logoscale=None, logomargin=None,
                logogap=None, crop_inner: float = None,
                crop_outer: float = None,
                eps_power: float = EPS_POWER, eps0: float = EPS0,
                constellations: bool = False, planet_labels: bool = False,
                constellation_color=CONSTELLATION_COLOR,
                constellation_max_elong: float = CONSTELLATION_MAX_ELONG,
                planet_color=PLANET_COLOR, planet_bodies=PLANET_BODIES,
                label_wfi: bool = LABEL_WFI, huebar=HUEBAR,
                inner_dir=None, inner_scale: float = INNER_SCALE,
                inner_glob: str = INNER_GLOB, inner_max_dt: float = None,
                inner_cmap=INNER_CMAP, inner_filt: bool = False,
                min_image=None, peg_median_frame=None, start_frame=None,
                persist_mode: str = PERSIST_MODE, epsilon: float = EPSILON,
                n_frames: int = N_FRAMES, m_rank: int = M_RANK,
                kappa: float = KAPPA,
                inner_mode: str = INNER_PERSIST_MODE,
                inner_epsilon=INNER_EPSILON, inner_n_frames=INNER_N_FRAMES,
                inner_m_rank=INNER_M_RANK, inner_kappa=INNER_KAPPA,
                inner_medfilter=INNER_MEDFILTER,
                fits_dir=None):
    """Render every FITS mosaic in `in_dir` to annotated JPEGs in `out_dir`.

    Parameters
    ----------
    in_dir, out_dir : path-like
        Input directory of FITS mosaics and output directory for JPEGs
        (created if absent).
    glob_pat : str
        Which files in `in_dir` to render, time-ordered by sorted name.
    name : str or None
        Output filename template, honored on every path (with or without
        persistence), formatted with `i` (frame index) and `stem` (input
        filename stem), e.g. ``'frame-{i:04d}.jpg'`` or ``'{stem}.jpg'``. Set to
        None to name each output after its input stem.
    plane : str or int
        For 3-D polarized products (PTM/PAM), which plane of the (B, pB, pB')
        leading axis to render: a name from {'B','pB','pBp'/"pB'"} or an integer
        index. The derived selector 'opB' renders the polarized-brightness
        magnitude sqrt(pB**2 + pB'**2). Defaults to 'B'. Ignored for 2-D products
        (CTM/CAM).

        'pBtB' is a color mix rather than a plane: planes 0 and 1 travel the
        whole pipeline together and land in separate channels of the output --
        R=tB, B=pB, G=their mean -- with `vmin`/`vmax` shared by both channels,
        each clipped to that range on its own BEFORE the mix, and `gamma`
        applied after it. `cmap` has no effect under it.
        It covers the ptm-d family too, whose plane 1 is already °pB, and it
        raises on a single-plane product, which has nothing to mix. See
        `neg_pb` for flagging the negative pB the mix exposes.

        'pratio' is the other color selector and splits the two quantities
        instead of mixing them: brightness comes from tB alone and color from
        the ratio pB/tB alone, interpolated between a warm and a cool marker of
        matched luminance (PRATIO_WARM, PRATIO_COOL, PRATIO_K, PRATIO_EPS).
        Hue therefore reads as polarization and luminance as brightness with
        neither disturbing the other, nothing can clip, and nothing reaches
        white -- which leaves white free to mean over-range brightness. It costs
        peak luminance: the top of its scale is 79% of white. `cmap` has no
        effect under it and `neg_pb` raises; see _ratio_rgb.
    neg_pb : bool or float
        Under plane='pBtB', redden pixels whose pB has gone negative. Thomson
        scattering makes pB positive definite, so a negative value is a pipeline
        artifact -- oversubtracted background, residual starlight, a level
        offset -- and the plain mix renders it merely dark, which reads as empty
        sky. This adds a gain x |pB| to the red channel alone (before the
        gamma), so those pixels stand out in red. False (the default) is off,
        True uses NEG_PB_GAIN (3), and a number sets the gain. Only meaningful
        under plane='pBtB'; raises under any other `plane`, 'pratio' included,
        where red belongs to a marker color rather than to tB and the lift would
        not show.

        Mind `min_valid`, which defaults above zero and so demotes every
        negative pixel to missing before the flag can see it -- on a plain PTM
        that is most of the field. Pass min_valid=-np.inf, or a floor below the
        noise, for the flag to have anything to mark.
    medfilter : int, (int, float) tuple, or None
        Spatial pre-filter applied to each frame as it is read, on the native
        grid, before the block-average and before any persistence filter. An
        integer N applies an N x N median; a tuple (N, pct) takes the pct'th
        percentile over the same N x N neighbourhood instead, so (5, 25) is the
        lower quartile of a 5 x 5 window -- harsher on stars and cosmic rays
        than a median, at the cost of biasing the photometry downward. N must be
        odd, and N=1 is a no-op. None (default) disables it.

        The filter is NaN-aware: missing pixels are left out of the
        neighbourhood rather than counted, and the percentile is taken over
        however many valid samples the window holds. That is not cosmetic -- the
        coverage boundary is ragged enough that at N=3 about 7% of the valid
        area sits in a window touching missing data. Cost is roughly 1.4 s per
        4096 x 4096 frame at N=3 and 6 s at N=5.
    mask_wfi : int, (int, float) tuple, or None
        Invalidate the pixels one WFI contributed, as each frame is read and
        before `medfilter` or anything downstream sees it. An integer in
        {1, 2, 3} names the WFI; a tuple (wfi, radius) also sets the radius in
        degrees from Sun center inside which pixels are KEPT, so the wedge is
        blanked only outside it. A bare integer uses MASK_WFI_RADIUS (8 deg, 32
        solar radii); a radius of None or 0 blanks the whole wedge. None
        (default) disables it.

        Ownership is a geometric estimate from the header's CTRXWFIn/CTRYWFIn
        centroids -- the fields `label_wfi` draws at -- assigning each pixel to
        the nearest CONTRIBUTING WFI, so a frame where the named instrument did
        not contribute passes through untouched. Those centroids rotate with
        the spacecraft, so the partition follows each frame's own header rather
        than being fixed once for the sequence. Keep the radius in mind: the
        three wedges meet within ~10 px of the Sun, so an unlimited mask takes
        a 120-degree slice right down to the disk.
    vmin, vmax, gamma, cmap, min_valid, max_valid, out_size, quality, slug,
    draw_timestamp, draw_sun, sun_diam_deg, sun_color :
        Photometric stretch, downsample, annotation, and Sun-disk controls;
        see `load_frame` and `render_frame`.
    type_label : str or None
        Override the auto data-product label (header TYPECODE/OBSCODE, e.g. "QAM")
        with an arbitrary string, e.g. "QuickLook data". None (default) keeps the
        header-derived label.
    month_abbr : bool
        Write the timestamp month as a 3-letter abbreviation ("2026-Aug-04")
        instead of the numeric month ("2026-08-04"). Default False.
    stamp_pos : {'upper-right', 'lower-right'}
        Corner for the data-type/timestamp pair. 'lower-right' puts the data
        type above the timestamp in the bottom corner.
    fontscale : float
        Multiplier on the base annotation font (FONT_SIZE, ~37 px); 1.5 restores
        the historical 56 px.
    margin : int
        Inset in pixels of every annotation from the frame edge -- slug,
        data-type/timestamp pair and logos alike -- and the gap between adjacent
        logos. Default MARGIN (20 px); it does not scale with `fontscale`.
    logo : path-like, tuple/list of path-like, or None
        Optional transparency-capable image (e.g. a PNG) overlaid in the
        lower-left corner, scaled to `logoheight` annotation line-heights and
        inset by `logomargin` (by default the same margin as the corner text).
        A tuple/list of paths is laid out side-by-side sharing a common bottom
        edge, `logogap` apart.
    logoheight : float or tuple/list of float
        Logo height in annotation line-heights (default 4). A tuple/list sizes
        each logo in `logo` independently and must match it in length.
    logoscale : float, tuple/list of float, or None
        Scales the logo the way `fontscale` scales the text: it stands in for
        `fontscale` in the logo's line-height, so logoscale=2.5 sizes the logo
        exactly as fontscale=2.5 with no logoscale would, whatever `fontscale`
        itself is. None (default) leaves the logo following `fontscale`. With a
        tuple/list `logo`, a matching tuple/list applies element-wise to the
        corresponding logos: logoscale=(2.5, 1.25) sizes the first logo as
        fontscale=2.5 would and the second as fontscale=1.25 would.
    logomargin : int or None
        Inset in pixels for the logos alone -- their left and bottom inset, and
        the gap between adjacent logos -- leaving the text annotations on
        `margin`. None (default) keeps the logos on `margin` too.
    logogap : int or None
        Gap in pixels between adjacent logos alone, leaving their inset from the
        frame edge on `logomargin`. None (default) keeps the gap on `logomargin`
        (which itself defaults to `margin`).
    crop_inner : float or None
        Radius in SOURCE pixels (native FITS resolution) around the frame center
        to black out; None (default) leaves the frame untouched. With `inner_dir`
        set, this disk is given over to the inner-corona source instead of blacked
        out, and doubles as an outer radius on that source, so the crop circle is
        the whole seam between the two datasets -- see render_frame.
    crop_outer : float or None
        Complementary crop: radius in SOURCE pixels around the frame center
        outside of which everything is blacked out (trims the outer FOV; combine
        with crop_inner for an annulus). None (default) leaves the frame untouched.
    eps_power, eps0 : float
        Radial (elongation) scaling: each pixel is multiplied by
        (eps/eps0)**eps_power, where eps is its elongation (angular distance from
        the Sun in the image plane, deg) and eps0 the datum elongation. Applied
        at render time in linear units, before the stretch, so any FITS dump
        stays unscaled. eps_power=0 (default) disables it; eps0 defaults to 10 deg.
    constellations, planet_labels : bool
        Sky overlays, both off by default and projected through the mosaic's
        celestial WCS. `constellations` draws the IAU constellation stick figures;
        `planet_labels` marks the bodies in `planet_bodies` (naked-eye planets +
        Moon + Uranus/Neptune) that fall within the frame with a text label.
    label_wfi : bool
        Off by default. Writes "WFI1"/"WFI2"/"WFI3" at each contributing
        instrument's center, taken from the header's CTRXWFIn/CTRYWFIn pixel
        coordinates and drawn only where the matching HAS_WFIn flag is set and
        the coordinates are positive. Uses the same font scaling as the slug.
    huebar : bool or None
        The 'pratio' hue key in the lower-right margin -- a bar of the rendered
        colors from 0% to 100% polarization, ticked every ten per cent and
        captioned HUEBAR_LABEL, sized in annotation line-heights so it follows
        `fontscale`.
        None (the default) draws it under plane='pratio' and nowhere else; True
        asks for it and raises under any other plane, whose colors a
        one-dimensional bar does not describe; False suppresses it (see
        _draw_huebar).
    constellation_max_elong : float
        Clip constellation lines to within this elongation (deg from the Sun);
        default 47. Vertices beyond it are dropped and crossing segments cut at it.
    constellation_color, planet_color : RGB tuple
        Colors for the two overlays. `planet_bodies` overrides which solar-system
        bodies the planet-label overlay considers.
    inner_dir : path-like or None
        Directory of inner-corona FITS frames -- CCOR (GOES-19), processed
        PUNCH/NFI, LASCO -- to composite into the central hole. The nearest-in-time
        frame is reprojected onto the render grid; each pixel is PUNCH where PUNCH
        is valid (>0), else the source where it covers -- or, with `crop_inner`
        set, simply the source inside that circle and PUNCH outside it. None
        (default) disables it.
        `inner_scale` multiplies the source's MSB values (=B-sun; 1.0 physical) for
        display, `inner_glob` selects the files, and `inner_max_dt` (minutes) caps
        how far in time a match may be (None = no cap). See render_frame.
    inner_cmap : Colormap, str or None
        Colormap for the inner-corona fill -- a Colormap object or a registered
        name like 'magma'. None (default) uses the blue analog of `cmap` (same
        luminance ramp, R/B swapped) so the fill stays visually distinct; pass
        `cmap_punch` to render it in the same colors as the PUNCH field instead.
    inner_filt : bool
        Composite the inner-corona source BEFORE the persistence filter rather
        than after it, so the inner corona is filtered along with the rest of the
        frame instead of being pasted onto the finished result. False (default)
        keeps the composite at render time. Requires `inner_dir`, and does
        nothing when `persist_mode` is 'none' -- there is no filter to precede.
    inner_mode, inner_epsilon, inner_n_frames, inner_m_rank, inner_kappa,
    inner_medfilter :
        Persistence of vision for the inner-corona layer, run independently of
        the main image's -- the alternative to `inner_filt`, which instead
        merges the source in so that one filter covers both. `inner_mode` takes
        the same values as `persist_mode` and is the switch: None (default)
        leaves the inner corona unfiltered, exactly as before. Requires
        `inner_dir`; setting it together with `inner_filt` raises.

        The other five default to INHERIT, meaning they take this call's
        main-image values (`epsilon`, `n_frames`, `m_rank`, `kappa`,
        `medfilter`), so only the ones that differ need naming. Pass a value
        explicitly -- including None for `inner_medfilter` -- to break step.
        See `render_sequence` for what the layer does and does not inherit from
        the main pipeline.
        With it on the source values are ordinary data downstream, so `min_image`
        and `peg_median_frame` act on them too (they do not when it is off), and
        a `fits_dir` dump contains them. `crop_inner` moves forward with the
        composite -- both the handover to the source and the knockout of the
        remainder -- and the fill mask follows the filter window rather than the
        single frame being rendered. See render_sequence.
    min_image : path-like or None
        FITS path to a static per-pixel floor image subtracted from every frame
        (in linear units, before the stretch) to remove the F-corona / stray-light
        / pedestal; resampled to the render grid if needed. None (default)
        disables it. See render_frame.
    peg_median_frame : int or None
        Frame number (index into the sorted input files) whose median -- measured
        after F-corona removal (`min_image` subtraction) -- becomes the target
        level. Every frame is then scalar-shifted so its own median matches it,
        holding the overall brightness steady across the movie. None (default)
        disables it; negative indices count from the end.
    start_frame : int or None
        Index of the first frame to write; earlier outputs are skipped. None
        (default) renders from the beginning. The result is identical to a full
        run -- for the multi-frame persistence modes, processing first backs up by
        n_frames-1 frames to prime the filter state, running those lead-in frames
        without writing them (e.g. n_frames=7, start_frame=1000 begins at 994 and
        renders from 1000). Output numbering is unchanged (`peg_median_frame` and
        the `name` index still refer to the full sequence).
    persist_mode, epsilon, n_frames, m_rank, kappa, fits_dir :
        Persistence-of-vision controls; see `render_sequence`. `persist_mode`
        defaults to 'none'. Any mode other than 'none' (or passing `fits_dir`)
        routes through `render_sequence`, which honors the same `name` template
        and optionally dumps per-frame FITS to `fits_dir`.

    Returns
    -------
    list[Path]
        The input files that were rendered, in render order.
    """
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob(glob_pat))

    # The negative-pB flag and the validity floor pull against each other: a
    # min_valid above zero demotes every negative pixel to NaN at the read, so
    # the flag would find nothing left to mark and the render would come back
    # reassuringly clean. Say so rather than let it look like a null result.
    if _neg_pb_gain(neg_pb) and min_valid > 0:
        print(f"neg_pb is on but min_valid={min_valid:.2e} > 0, so negative pB "
              f"is demoted to missing at load and nothing will be flagged; "
              f"pass min_valid=-np.inf (or below the noise) to see it")

    # Median pegging: measure the reference frame's median (after F-corona
    # removal) once, so every frame can be scalar-shifted to match it below.
    peg_median_to = None
    if peg_median_frame is not None and peg_median_frame is not False:
        if not -len(files) <= peg_median_frame < len(files):
            raise ValueError(f"peg_median_frame {peg_median_frame} out of range "
                             f"for {len(files)} frame(s)")
        rdata, _ = load_frame(files[peg_median_frame], out_size=out_size,
                              min_valid=min_valid, max_valid=max_valid,
                              plane=plane, medfilter=medfilter,
                              mask_wfi=mask_wfi)
        if min_image is not None:
            rdata = rdata - _min_image_for(min_image, rdata.shape[-2:])
        # One target per channel under a mix plane, since the channels are
        # different quantities at different levels; a scalar otherwise.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN slices
            peg = np.nanmedian(rdata, axis=(-2, -1))
        if not np.all(np.isfinite(peg)):
            print(f"peg_median_frame {peg_median_frame} has no valid median; "
                  f"pegging disabled")
        else:
            peg_median_to = float(peg) if peg.ndim == 0 else peg.astype(float)

    # Shared render/annotation knobs handed to render_frame (directly, or via
    # render_to_jpeg / render_sequence).
    render_kw = dict(vmin=vmin, vmax=vmax, gamma=gamma, cmap=cmap,
                     neg_pb=neg_pb, quality=quality,
                     slug=slug, draw_timestamp=draw_timestamp,
                     type_label=type_label, month_abbr=month_abbr,
                     draw_sun=draw_sun, sun_diam_deg=sun_diam_deg,
                     sun_color=sun_color, stamp_pos=stamp_pos, fontscale=fontscale,
                     margin=margin, logo=logo, logoheight=logoheight,
                     logoscale=logoscale, logomargin=logomargin,
                     logogap=logogap, crop_inner=crop_inner,
                     crop_outer=crop_outer,
                     eps_power=eps_power, eps0=eps0,
                     constellations=constellations, planet_labels=planet_labels,
                     constellation_color=constellation_color,
                     constellation_max_elong=constellation_max_elong,
                     planet_color=planet_color, planet_bodies=planet_bodies,
                     label_wfi=label_wfi, huebar=huebar,
                     inner_dir=inner_dir, inner_scale=inner_scale,
                     inner_glob=inner_glob, inner_max_dt=inner_max_dt,
                     inner_cmap=inner_cmap,
                     min_image=min_image, peg_median_to=peg_median_to,
                     out_size=out_size, min_valid=min_valid,
                     max_valid=max_valid, plane=plane, medfilter=medfilter,
                     mask_wfi=mask_wfi)

    start = 0 if start_frame is None else start_frame
    if not 0 <= start < max(1, len(files)):
        raise ValueError(f"start_frame {start_frame} out of range for "
                         f"{len(files)} frame(s)")

    if (persist_mode == 'none' and name is not None and fits_dir is None
            and inner_mode is None):
        # Faithful to the notebook's first "render all frames" loop. No filter
        # state here, so start_frame just skips straight to that frame.
        for i in tqdm(range(start, len(files))):
            f = files[i]
            render_to_jpeg(f, out_dir / name.format(i=i, stem=f.stem),
                           **render_kw)
    else:
        render_sequence(files, out_dir, mode=persist_mode, epsilon=epsilon,
                        n=n_frames, m=m_rank, kappa=kappa, inner_filt=inner_filt,
                        inner_mode=inner_mode, inner_epsilon=inner_epsilon,
                        inner_n_frames=inner_n_frames, inner_m_rank=inner_m_rank,
                        inner_kappa=inner_kappa, inner_medfilter=inner_medfilter,
                        fits_dir=None if fits_dir is None else Path(fits_dir),
                        name=('{stem}.jpg' if name is None else name),
                        start=start, **render_kw)

    print(f"Done. {len(files) - start} JPEG(s) written to {out_dir}")
    return files


# --------------------------------------------------------------------------- #
# Inline display
# --------------------------------------------------------------------------- #

def _as_frame(cube, out_size, min_valid, max_valid, plane,
              medfilter=MEDFILTER, mask_wfi=MASK_WFI):
    """Resolve a "PUNCH cube" -- a punchbowl NDCube or a path to a FITS mosaic --
    to a rendered (data, header) via the same prep load_frame uses. out_size=None
    keeps the native resolution (no downsample)."""
    if isinstance(cube, (str, Path)):
        with fits.open(cube) as hdul:
            header = hdul[1].header
            data = hdul[1].data
    elif hasattr(cube, "meta") and hasattr(cube, "wcs"):   # punchbowl NDCube
        data = np.asarray(cube.data)
        header = cube.meta.to_fits_header(wcs=cube.wcs, write_celestial_wcs=True)
    else:
        raise TypeError("cube must be an NDCube or a path to a FITS mosaic; "
                        f"got {type(cube).__name__}")
    if out_size is None:
        out_size = np.asarray(data).shape[-1]              # native, no downsample
    return _process_frame(data, header, out_size, min_valid, max_valid, plane,
                          medfilter, mask_wfi)


def show_frame(cube, ax=None, out_size=None, plane=PLANE,
               min_valid: float = MIN_VALID, max_valid: float = MAX_VALID,
               medfilter=MEDFILTER, mask_wfi=MASK_WFI,
               cmap=cmap_punch, figsize=(8, 8), **render_kw):
    """Render a single PUNCH frame and show it as a static matplotlib pane.

    `cube` is a punchbowl NDCube or a path to a FITS mosaic. The frame is run
    through the full render_frame pipeline (stretch, Sun disk, overlays,
    annotations, ... -- pass any render_frame keyword such as vmin/vmax, cmap,
    slug, constellations, inner_dir), then drawn into `ax` (a new figure if None) as a
    finished RGB image. Returns the Axes. out_size=None renders at native
    resolution; pass e.g. out_size=1024 to downsample first.

    The sequence-only controls (persist_mode, peg_median_frame) do not apply --
    this is a single frame. In a notebook, run %matplotlib inline first, since
    importing this module forces the non-interactive Agg backend."""
    import matplotlib.pyplot as plt
    data, header = _as_frame(cube, out_size, min_valid, max_valid, plane,
                             medfilter, mask_wfi)
    img = render_frame(data, header, None, plane=plane, cmap=cmap,
                       max_valid=max_valid, **render_kw)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.imshow(np.asarray(img))
    ax.set_axis_off()
    return ax
