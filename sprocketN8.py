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

from sprocketDetect import (roiPixels, rowProfile, runs, gateReference, sizeBand,
                            joinRuns, holeEdge, edgeShift)

VERSION = '1.0'

def sprocketN8(img,
               roi         = (0.01, 0.06, 0.0, 1.0),
               thresholds  = (0.35, 0.5),
               filterSize  = 25,
               refFrac     = 0.96,
               nominalSize = 0.65,
               sizeTol     = 0.20,
               colStep     = 2,
               maxGap      = 0.012,
               peakQ       = 98,
               horizontal  = False,
               hRef        = None,
               hSearch     = 6.0,
               hBand       = 1.5,
               info        = None,
               vRef        = None,
               nominalPx   = None,
               sizeRel     = 0.25,
               minRun      = 0.01,
               cornerRel   = 0.12,
               holeRel     = 0.3):

    dy, dx = img.shape[0], img.shape[1]
    if info is not None:
        info.clear()
        info.update(found=False, route='none')

    x0, x1, y0, y1 = roiPixels(img, roi)
    rowmed = rowProfile(img, x0, x1, y0, y1, colStep)
    reference = gateReference(rowmed, peakQ)
    if reference is None:
        return (0, 0)
    thr = refFrac * reference
    starts, ends = runs(rowmed > thr)
    if starts.size == 0:
        return (0, 0)
    bridged = 0
    gapPx = int(maxGap*dy)
    if gapPx > 0 and starts.size > 1:
        s2, e2 = joinRuns(starts, ends, gapPx)
        bridged = int(starts.size - s2.size)
        starts, ends = s2, e2
    keep = (ends - starts) >= max(2, int(minRun*dy))
    starts, ends = starts[keep] + y0, ends[keep] + y0
    if starts.size == 0:
        return (0, 0)

    nomPx, loBand, hiBand = sizeBand(dy, nominalPx, sizeRel, nominalSize, sizeTol)
    target = float(vRef) if vRef is not None else 0.5*dy
    n = starts.size
    short = (ends - starts) < holeRel*nomPx
    gaps = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            gaps.append((int(ends[i]), int(starts[j]), i, j))
            if not short[j]:
                break

    lo = hi = None
    centerF = None
    route = 'none'
    holes = []
    clean = [g for g in gaps if loBand < g[1] - g[0] < hiBand]
    if clean:
        lo, hi, i, j = min(clean, key=lambda g: abs((g[1] - g[0]) - nomPx)
                                                + abs(0.5*(g[0] + g[1]) - target))
        centerF = 0.5*(lo + hi)
        route = 'clean'
        holes = [i, j]
    else:
        cand = []
        for k in range(n):
            if ends[k] < y1:
                cand.append((ends[k] + 0.5*nomPx, 'upper edge', k))
            if starts[k] > y0:
                cand.append((starts[k] - 0.5*nomPx, 'lower edge', k))
        if vRef is not None:
            cand = [c for c in cand if abs(c[0] - target) <= sizeRel*nomPx]
        if cand:
            centerF, route, k = min(cand, key=lambda c: abs(c[0] - target))
            centerF = float(centerF)
            if route == 'upper edge':
                lo, hi = int(ends[k]), int(ends[k]) + nomPx
                holes = [k]
            else:
                lo, hi = int(starts[k]) - nomPx, int(starts[k])
                holes = [k]

    if centerF is None:
        yShift = 0
        center = dy//2
    else:
        center = int(round(centerF)) if route != 'clean' else (lo + hi)//2
        yShift = dy//2 - center if vRef is None else int(round(float(vRef) - centerF))

    holeRuns = [(int(starts[k]), int(ends[k])) for k in holes]
    if info is not None and centerF is not None:
        info.update(found=True, route=route, lo=int(lo), hi=int(hi), center=int(center),
                    size=int(hi - lo), nominal=nomPx, bridged=bridged, centerf=centerF,
                    holes=holeRuns)

    xShift = 0
    if horizontal:
        wroi = x1 - x0
        edges, bands = [], []
        mirror = False
        corner = int(round(cornerRel*nomPx))
        for a, b in holeRuns:
            la = a + (corner if a > y0 else 0)
            lb = b - (corner if b < y1 else 0)
            if lb - la < 4:
                edges.append(None)
                bands.append(None)
                continue
            ry = min(int(round(hBand*wroi)), lb - la)
            c = (la + lb)//2
            ry0, ry1 = c - ry//2, c + ry//2
            e, mirror = holeEdge(img, ry0, ry1, x0, x1, hSearch, thr)
            edges.append(e)
            bands.append((int(ry0), int(ry1)))
        found = [e for e in edges if e is not None]
        edge = round(sum(found)/len(found), 2) if found else None
        hroute = 'none'
        if edge is not None:
            xShift, hroute = edgeShift(edge, hRef, x0, x1, mirror)
        if info is not None:
            info.update(edge=edge, hroute=hroute, hlimit=int(wroi),
                        hrows=bands[0] if bands else None,
                        hrows2=bands[1] if len(bands) > 1 else None,
                        edges=edges,
                        skew=(round(edges[1] - edges[0], 2)
                              if len(edges) == 2 and None not in edges else None))

    return (xShift, yShift)
