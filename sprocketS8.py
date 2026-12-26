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

def sprocketS8(img,
                       roi         = (0.01, 0.06, 0.1, 0.9),
                       thresholds  = (0.35, 0.5),
                       filterSize  = 25,
                       refFrac     = 0.96,
                       nominalSize = 0.23,
                       sizeTol     = 0.06,
                       colStep     = 2,
                       maxGap      = 0.012,
                       peakQ       = 90,
                       horizontal  = False,
                       hRef        = None,
                       hSearch     = 2.0,
                       hBand       = 1.5,
                       info        = None,
                       vRef        = None,
                       nominalPx   = None,
                       sizeRel     = 0.25):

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

    k  = int(np.argmax(ends - starts))
    lo = starts[k] + y0
    hi = ends[k]   + y0
    sprocketSize = hi - lo

    nomPx, loBand, hiBand = sizeBand(dy, nominalPx, sizeRel, nominalSize, sizeTol)

    gapPx = int(maxGap*dy)
    bridged = 0
    if gapPx > 0 and starts.size > 1:
        s2, e2 = joinRuns(starts, ends, gapPx)
        k2 = int(np.argmax(e2 - s2))
        size2 = e2[k2] - s2[k2]
        if loBand < size2 < hiBand and (not (loBand < sprocketSize < hiBand)
                                        or abs(size2 - nomPx) < abs(sprocketSize - nomPx)):
            lo = s2[k2] + y0
            hi = e2[k2] + y0
            sprocketSize = hi - lo
            bridged = int(np.count_nonzero((starts >= s2[k2]) & (ends <= e2[k2]))) - 1

    if loBand < sprocketSize < hiBand:
        centerF = 0.5*(lo + hi)
        route = 'clean'
    elif sprocketSize >= hiBand:
        centerF = hi - 0.5*nomPx
        route = 'lower edge'
        if vRef is not None:
            up = lo + 0.5*nomPx
            if abs(up - float(vRef)) < abs(centerF - float(vRef)):
                centerF, route = up, 'upper edge'
    else:
        centerF = None
        sprocketSize   = 0
        route = 'too small'
    sprocketCenter = ((lo + hi)//2 if route == 'clean' else
                      hi - nomPx//2 if route == 'lower edge' else
                      lo + nomPx//2 if route == 'upper edge' else dy//2)
    if centerF is None:
        yShift = 0
    elif vRef is None:
        yShift = dy//2 - sprocketCenter
    else:
        yShift = int(round(float(vRef) - centerF))

    if info is not None:
        info.update(found=(route != 'too small'), route=route, lo=int(lo), hi=int(hi),
                    center=int(sprocketCenter), size=int(hi - lo), nominal=nomPx,
                    bridged=bridged, centerf=centerF)

    xShift = 0
    if horizontal:
        wroi   = x1 - x0
        edge   = None
        hroute = 'none'
        hrows  = None
        if sprocketSize > 0:
            ry  = max(2, min(int(round(hBand*wroi)), int(0.8*min(sprocketSize, nomPx))))
            ry0 = max(0,  sprocketCenter - ry//2)
            ry1 = min(dy, sprocketCenter + ry//2)
            hrows = (int(ry0), int(ry1))
            edge, mirror = holeEdge(img, ry0, ry1, x0, x1, hSearch, refFrac * reference)
            if edge is not None:
                xShift, hroute = edgeShift(edge, hRef, x0, x1, mirror)
        if info is not None:
            info.update(edge=edge, hroute=hroute, hlimit=int(wroi), hrows=hrows)

    return (xShift, yShift)
