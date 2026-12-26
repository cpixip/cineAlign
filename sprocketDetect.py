# cineAlign -- aligning film scans in position and colour
#
# Copyright (C) 2026 Dr. R. Henkel
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version. See <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Commercial licences are available for use cases the GPL does not cover.
# Enquiries: license@pixelcircus.com

import numpy as np

VERSION = '1.0'

FORMATS = ('S8', 'N8')
FORMAT_NAMES = {'S8': 'Super 8', 'N8': 'Normal 8'}

ROI_DEFAULT = {'S8': (0.01, 0.06, 0.1, 0.9),
               'N8': (0.01, 0.06, 0.0, 1.0)}

def detector(fmt):
    if fmt == 'N8':
        from sprocketN8 import sprocketN8
        return sprocketN8
    if fmt == 'S8':
        from sprocketS8 import sprocketS8
        return sprocketS8
    raise ValueError('unknown film format %r (S8 or N8)' % (fmt,))

def roiPixels(img, roi):
    dy, dx = img.shape[0], img.shape[1]
    return int(roi[0]*dx), int(roi[1]*dx), int(roi[2]*dy), int(roi[3]*dy)

def rowProfile(img, x0, x1, y0, y1, colStep):
    strip = img[y0:y1, x0:x1:colStep]
    if strip.ndim == 3:
        strip = strip.mean(axis=2)
    strip = np.ascontiguousarray(strip.astype(np.float32))
    return np.median(strip, axis=1)

def runs(mask):
    m = np.empty(mask.size + 2, np.int8); m[0] = 0; m[-1] = 0; m[1:-1] = mask
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

def gateReference(rowmed, peakQ):
    if rowmed.size == 0 or rowmed.max() <= 0:
        return None
    peak = float(np.percentile(rowmed, peakQ))
    s, e = runs(rowmed > (0.90 * peak))
    if s.size == 0:
        return None
    kb = int(np.argmax(e - s))
    b_lo, b_hi = s[kb], e[kb]
    c0 = b_lo + (b_hi - b_lo)//3
    c1 = b_hi - (b_hi - b_lo)//3
    if c1 <= c0:
        c0, c1 = b_lo, b_hi
    reference = float(np.median(rowmed[c0:c1]))
    return reference if reference > 0 else None

def sizeBand(dy, nominalPx, sizeRel, nominalSize, sizeTol):
    if nominalPx:
        return (int(round(nominalPx)), int(nominalPx*(1.0 - sizeRel)),
                int(nominalPx*(1.0 + sizeRel)))
    return (int(nominalSize*dy), int((nominalSize - sizeTol)*dy),
            int((nominalSize + sizeTol)*dy))

def joinRuns(starts, ends, gapPx):
    keep = (starts[1:] - ends[:-1]) > gapPx
    return (starts[np.concatenate(([True], keep))],
            ends[np.concatenate((keep, [True]))])

def holeEdge(img, ry0, ry1, x0, x1, hSearch, thr):
    dx = img.shape[1]
    wroi = x1 - x0
    mirror = (x0 + x1) > dx
    if mirror:
        rx0 = max(0, x0 - int(round(hSearch*wroi)))
        hstrip = img[ry0:ry1, rx0:x1][:, ::-1]
    else:
        rx1 = min(dx, x1 + int(round(hSearch*wroi)))
        hstrip = img[ry0:ry1, x0:rx1]
    if hstrip.ndim == 3:
        hstrip = hstrip.mean(axis=2)
    hstrip = np.ascontiguousarray(hstrip.astype(np.float32))
    if not hstrip.size:
        return None, mirror
    colmed = np.median(hstrip, axis=0)
    hmask = colmed > thr
    past = np.flatnonzero(~hmask[wroi:])
    if not past.size:
        return None, mirror
    i = wroi + int(past[0])
    a = float(colmed[i - 1]) if i > 0 else thr
    b = float(colmed[i])
    frac = (a - thr)/(a - b) if a > thr and a > b else 1.0
    if mirror:
        return round((x1 - 1) - ((i - 1) + frac), 2), mirror
    return round(x0 + (i - 1) + frac, 2), mirror

def edgeShift(edge, hRef, x0, x1, mirror):
    if hRef is None:
        return int(round((x0 - 1 if mirror else x1) - edge)), 'found'
    off = float(hRef) - edge
    if abs(off) > (x1 - x0):
        return 0, 'discarded'
    return int(round(off)), 'found'
