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

import datetime
import inspect
import json
import os
import re
import sys
import time

from multiprocessing.pool import ThreadPool

time_msec = lambda: int(round(time.time() * 1000))

import sprocketDetect
from sprocketDetect     import detector, FORMATS, FORMAT_NAMES
from shiftImg           import shiftImg
from write16            import writeTIF16
from cubeLut            import CubeLut
import cubeLut
import cinemedia as cm

VERSION          = '3.0'

def version(mod):
    try:
        return tuple(int(v) for v in str(getattr(mod, 'VERSION', '0')).split('.')[:2])
    except ValueError:
        return (0,)

def staleModule(mod, need, names=()):
    if version(mod) >= need and all(hasattr(mod, n) for n in names):
        return None
    return '%s  (version %s, %s or newer needed)' % (
        getattr(mod, '__file__', mod.__name__), getattr(mod, 'VERSION', 'none'),
        '.'.join(str(v) for v in need))

def staleExit(prog, lines):
    sys.exit('\n%s: older files were loaded -- replace them with the ones delivered '
             'with %s, or remove the old copies:\n   %s\n' % (prog, prog, '\n   '.join(lines)))

_old = [t for t in (staleModule(cm, (1, 0), ('scan', 'check', 'read_frame', 'frame_name',
                                       'frame_number', 'WORK_DIRS', 'IMAGE_EXTS')),
                    staleModule(cubeLut, (1, 1))) if t]
_old += [t for t in (staleModule(sprocketDetect, (1, 0), ('detector', 'FORMATS', 'ROI_DEFAULT')),)
         if t]
if not _old:
    for _f in FORMATS:
        _det = detector(_f)
        _m = sys.modules[_det.__module__]
        _t = staleModule(_m, (1, 0))
        if _t is None and not all(n in inspect.signature(_det).parameters
                                  for n in ('info', 'hRef', 'hBand', 'vRef', 'nominalPx')):
            _t = '%s  (parameters info/hRef/hBand/vRef/nominalPx missing)' % _m.__file__
        if _t:
            _old.append(_t)
if _old:
    staleExit('cineAlign', _old)

defaultDir       = '.'
saveDir          = '02_align'

extensionList    = [e.lstrip('.') for e in cm.IMAGE_EXTS]

OWN_OUTPUT       = re.compile(r'^(frame_\d{8}|ALN_\d+|SPR_\d+)\.tif$', re.IGNORECASE)

def defaultOutput(inputDir):
    return os.path.join(os.path.dirname(os.path.abspath(inputDir)), saveDir)

def resolveOutput(inputDir, outputDir):
    if os.path.isabs(outputDir):
        return os.path.normpath(outputDir)
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(inputDir)), outputDir))

def countImages(dirs):
    exts = cm.IMAGE_EXTS
    n = 0
    for d in set(dirs):
        try:
            with os.scandir(d) as it:
                n += sum(1 for e in it if e.name.lower().endswith(exts) and e.is_file())
        except OSError:
            pass
    return n

alignSprocket    = True

LUT_NAME         = 'csample.cube'
LUT_RANGE        = re.compile(r'^csample_(\d+)-(\d+)(?:_.*)?\.cube$', re.IGNORECASE)
LUT_SUBDIR       = '_LUT'

def lutDirs(*dirs):
    out = []
    for d in dirs:
        out += [os.path.join(d, LUT_SUBDIR), d]
    return out

RUN_LOG          = 'cineAlign_run.json'

FORMAT_DEFAULT   = 'S8'
ROI_DEFAULT      = sprocketDetect.ROI_DEFAULT[FORMAT_DEFAULT]

def roiDefault(fmt=FORMAT_DEFAULT):
    return sprocketDetect.ROI_DEFAULT[fmt]

def checkFormat(fmt):
    return fmt if fmt in FORMATS else FORMAT_DEFAULT
WORK_SUBDIR      = '_cineAlign'
ROI_FILE         = 'cineAlign.json'

def roiPath(inputDir):
    return os.path.join(inputDir, WORK_SUBDIR, ROI_FILE)

def checkRoi(roi):
    r = tuple(float(v) for v in roi)
    if len(r) != 4 or not (0.0 <= r[0] < r[1] <= 1.0 and 0.0 <= r[2] < r[3] <= 1.0):
        raise ValueError('search area %s is not (left, right, top, bottom) within 0..1' % (roi,))
    return r

def loadRoi(inputDir):
    try:
        with open(roiPath(inputDir), encoding='utf-8') as fh:
            return checkRoi(json.load(fh)['roi'])
    except (OSError, ValueError, KeyError, TypeError):
        return None

def loadAlign(inputDir):
    out = {'roi': None, 'vertical': None, 'horizontal': False, 'edge_ref': None,
           'hole_ref': None, 'format': FORMAT_DEFAULT}
    try:
        with open(roiPath(inputDir), encoding='utf-8') as fh:
            doc = json.load(fh)
        out['format'] = checkFormat(doc.get('format', FORMAT_DEFAULT))
        out['roi'] = checkRoi(doc['roi'])
        if doc.get('vertical') is not None:
            out['vertical'] = bool(doc['vertical'])
        out['horizontal'] = bool(doc.get('horizontal', False))
        ref = doc.get('edge_ref')
        if ref is not None and doc.get('edge_method') == EDGE_METHOD:
            out['edge_ref'] = float(ref)
        hole = doc.get('hole_ref')
        if isinstance(hole, dict) and hole.get('center') is not None and hole.get('size'):
            out['hole_ref'] = {'center': float(hole['center']), 'size': float(hole['size'])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return out

def saveRoi(inputDir, roi, horizontal=False, edgeRef=None, vertical=True, holeRef=None,
            fmt=FORMAT_DEFAULT):
    path = roiPath(inputDir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'format': checkFormat(fmt),
                   'vertical': bool(vertical),
                   'horizontal': bool(horizontal),
                   'roi': [round(float(v), 4) for v in checkRoi(roi)],
                   'edge_ref': round(float(edgeRef), 2) if edgeRef is not None else None,
                   'edge_method': EDGE_METHOD,
                   'hole_ref': ({'center': round(float(holeRef['center']), 2),
                                 'size': round(float(holeRef['size']), 1)}
                                if holeRef is not None else None)}, fh, indent=1)
        fh.write('\n')

EDGE_SAMPLES = 50
EDGE_METHOD  = 2

def edgeSamplePaths(imgPaths, samples=EDGE_SAMPLES):
    n = len(imgPaths)
    a, b = n // 3, max(n // 3 + 1, n - n // 3)
    mid = imgPaths[a:b]
    if len(mid) <= samples:
        return list(mid)
    return [mid[int(round(k * (len(mid) - 1) / (samples - 1)))] for k in range(samples)]

MEASURE_TOL = 0.20

def measureRef(imgPaths, roi=None, samples=EDGE_SAMPLES, cancelled=None, fmt=FORMAT_DEFAULT):
    roi = roi if roi is not None else roiDefault(fmt)
    detect = detector(fmt)
    paths = edgeSamplePaths(imgPaths, samples)

    def one(p):
        if cancelled is not None and cancelled():
            return None
        try:
            info = {}
            detect(cm.read_frame(p), roi=roi, horizontal=True, info=info,
                   sizeTol=MEASURE_TOL)
            return info
        except Exception:
            return None

    pool = ThreadPool()
    try:
        infos = pool.map(one, paths)
    finally:
        pool.close()
        pool.join()
    if cancelled is not None and cancelled():
        return (None, 0, 0, 0)
    infos = [i for i in infos if i]
    clean = [i for i in infos if i.get('route') == 'clean']
    edges = sorted(i['edge'] for i in infos if i.get('edge') is not None)

    def median(v):
        v = sorted(v)
        return float(v[len(v) // 2]) if v and 2 * len(v) >= len(paths) else None

    ref = {'center': median([i['centerf'] for i in clean]),
           'size': median([i['hi'] - i['lo'] for i in clean]),
           'edge': median(edges)}
    if ref['center'] is None or ref['size'] is None:
        ref['center'] = ref['size'] = None
    return (ref, len(clean), len(edges), len(paths))

def measureEdgeRef(imgPaths, roi=None, samples=EDGE_SAMPLES, cancelled=None, fmt=FORMAT_DEFAULT):
    roi = roi if roi is not None else roiDefault(fmt)
    detect = detector(fmt)
    paths = edgeSamplePaths(imgPaths, samples)

    def one(p):
        if cancelled is not None and cancelled():
            return None
        try:
            info = {}
            detect(cm.read_frame(p), roi=roi, horizontal=True, info=info)
            return info.get('edge')
        except Exception:
            return None

    pool = ThreadPool()
    try:
        edges = pool.map(one, paths)
    finally:
        pool.close()
        pool.join()
    if cancelled is not None and cancelled():
        return (None, 0, 0)
    edges = sorted(e for e in edges if e is not None)
    if not edges or 2 * len(edges) < len(paths):
        return (None, len(edges), len(paths))
    return (float(edges[len(edges) // 2]), len(edges), len(paths))

SHIFT_LOG = None

PREVIEW = None

def processImage(para):
    imgPath, outputName, lut, align = para[:4]
    fmt = checkFormat(para[7]) if len(para) > 7 else FORMAT_DEFAULT
    roi = para[4] if len(para) > 4 and para[4] is not None else roiDefault(fmt)
    hRef = para[5] if len(para) > 5 else None
    hole = para[6] if len(para) > 6 else None
    horiz = hRef is not None
    search = align or horiz

    try:
        inputImg = cm.read_frame(imgPath)

        if search:
            log = SHIFT_LOG
            info = {} if log is not None else None
            shiftX, shiftY = detector(fmt)(inputImg, roi=roi, horizontal=horiz, hRef=hRef,
                                           info=info, **holeArgs(hole))
            if not align:
                shiftY = 0
            if log is not None:
                log[imgPath] = (int(shiftY) if align else None, info.get('route', 'none'),
                                int(shiftX) if horiz else None,
                                info.get('hroute', 'none') if horiz else None)

        if lut is not None:
            inputImg = lut.apply(inputImg)

        outputImage = shiftImg(inputImg, shiftX, shiftY) if search else inputImg

        writeTIF16(outputName, outputImage)

        preview = PREVIEW
        if preview is not None:
            preview['last'] = (imgPath, outputImage)

    except Exception as e:
        return (False, imgPath, '%s: %s' % (type(e).__name__, e))

    return (True, imgPath, '')

def holeArgs(hole):
    if not hole:
        return {}
    return {'vRef': hole['center'], 'nominalPx': hole['size']}

def makeOutputName(outputDir, imgPath):
    return os.path.join(outputDir, cm.frame_name(cm.frame_number(imgPath)))

def checkIndexCollisions(pairs):
    seen      = {}
    collided  = []
    for imgPath, outName in pairs:
        key = os.path.normcase(os.path.abspath(outName))
        if key in seen:
            collided.append((seen[key], imgPath, outName))
        else:
            seen[key] = imgPath
    return collided

def findLuts(dirs, cache):
    def load(p):
        p = os.path.abspath(p)
        if p not in cache:
            cache[p] = CubeLut(p)
        return cache[p]

    for d in dirs:
        if not os.path.isdir(d):
            continue
        base, ranges = None, []
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not os.path.isfile(p):
                continue
            if f.lower() == LUT_NAME:
                base = load(p)
                continue
            m = LUT_RANGE.match(f)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a > b:
                    raise ValueError('LUT %s: the range starts behind its end' % p)
                ranges.append([a, b, load(p)])
        if base is None and not ranges:
            continue
        ranges.sort(key=lambda r: r[0])
        for r0, r1 in zip(ranges, ranges[1:]):
            if r1[0] <= r0[1]:
                raise ValueError(
                    'range LUTs overlap:\n'
                    '          %s\n          %s' % (r0[2].path, r1[2].path))
        return base, ranges
    return None, []

def lutFor(idx, base, ranges):
    for a, b, lut in ranges:
        if a <= idx <= b:
            return lut
    return base

def sceneEntry(name, imgs, base, ranges):
    per = []
    counts = {}
    for imgPath in imgs:
        lut = lutFor(cm.frame_number(imgPath), base, ranges)
        per.append(lut)
        counts[id(lut)] = counts.get(id(lut), 0) + 1
    scene = {'name': name, 'frames': len(imgs),
             'base': base, 'baseFrames': counts.get(id(base), 0),
             'ranges': [(a, b, lut, counts.get(id(lut), 0)) for a, b, lut in ranges]}
    return scene, per

def staleOutputs(targetDir, planned):
    if not os.path.isdir(targetDir):
        return []
    keep = set(os.path.normcase(os.path.abspath(p)) for p in planned)
    out = []
    with os.scandir(targetDir) as it:
        for e in it:
            if OWN_OUTPUT.match(e.name) and e.is_file() \
                    and os.path.normcase(os.path.abspath(e.path)) not in keep:
                out.append(e.path)
    return sorted(out)

NOTES        = []
OUTPUT_DIRS  = []

class LooseLayout(ValueError):

    def __init__(self, message, frames):
        super().__init__(message)
        self.frames = frames

def makeOutputDirs():
    for d in OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)

def collectTasks(inputDir, outputDir, makeDirs=True, progress=None, flatOnly=False):
    say = progress or (lambda text: None)
    say('reading %s' % inputDir)
    lay = cm.scan(inputDir)
    outN = os.path.normcase(os.path.abspath(outputDir))
    below = [c for c in lay.containers if os.path.normcase(os.path.abspath(c.path)) != outN]
    if lay.mode == 'loose':
        if flatOnly or not any(c.kind == 'images' for c in below):
            lay = lay.as_flat()
        else:
            raise LooseLayout(cm.Layout(lay.path, 'loose', below, lay.loose).loose_message(),
                              len(lay.loose))
    else:
        lay = cm.Layout(lay.path, lay.mode, below)
    imgs = [c for c in lay.containers if c.kind == 'images']
    vids = [c for c in lay.containers if c.kind == 'video']

    del NOTES[:]
    if vids:
        NOTES.append('%d video file(s) skipped -- cineAlign reads image folders only' % len(vids))
    ign = sum(c.ignored for c in imgs)
    if ign:
        NOTES.append('%d image file(s) in another format ignored' % ign)
    issues = cm.check(cm.Layout(lay.path, lay.mode, imgs))
    bad = [i for i in issues if i.kind in ('no_number', 'duplicate', 'overlap')]
    if bad:
        raise RuntimeError(
            'cannot process %s:\n' % inputDir
            + '\n'.join('        - ' + i.message for i in bad[:8])
            + ('\n        - ... %d more' % (len(bad) - 8) if len(bad) > 8 else '')
            + '\n        Every file needs a unique frame number at the end of its name,\n'
              '        as DaVinci writes it (e.g. Frame_00012345.tif) -- gaps are fine.')
    NOTES.extend(i.message for i in issues if i.kind == 'order')

    lutCache   = {}
    pairs      = []
    luts       = []
    scenes     = []
    dirsToMake = []
    planned    = {}
    mode = 'mirror' if lay.mode == 'project' else 'flat'

    for c in imgs:
        say('reading %s' % c.path)
        if mode == 'mirror':
            targetDir = os.path.join(outputDir, c.name)
            base, ranges = findLuts(lutDirs(c.path, inputDir), lutCache)
            name = c.name
        else:
            targetDir = outputDir
            base, ranges = findLuts(lutDirs(inputDir), lutCache)
            name = ''
        dirsToMake.append(targetDir)
        scene, per = sceneEntry(name, c.files, base, ranges)
        scenes.append(scene)
        for imgPath, lut in zip(c.files, per):
            out = makeOutputName(targetDir, imgPath)
            pairs.append((imgPath, out))
            luts.append(lut)
            planned.setdefault(targetDir, []).append(out)

    say('checking %d frames' % len(pairs))
    collided = checkIndexCollisions(pairs)
    if collided:
        first = collided[0]
        raise RuntimeError(
            'output names are not unique -- two input files have the same frame number.\n'
            '        %d collisions, the first:\n'
            '          %s\n'
            '          %s\n'
            '        -> both would be written to %s.'
            % (len(collided), first[0], first[1], os.path.basename(first[2])))

    stale = []
    for d in dirsToMake:
        stale += staleOutputs(d, planned.get(d, []))

    OUTPUT_DIRS[:] = dirsToMake
    if makeDirs:
        makeOutputDirs()

    tasks = [[imgPath, outName, lut] for (imgPath, outName), lut in zip(pairs, luts)]
    return tasks, scenes, [], stale, mode

def summaryLines(tasks, scenes, emptyDirs, stale, mode, align, roi=None, frameRange=None,
                 horizontal=False, edgeRef=None, holeRef=None, fmt=FORMAT_DEFAULT):
    hz = horizontal and edgeRef is not None
    what = ('align to sprocket hole, vertically and horizontally' if align and hz
            else 'align to sprocket hole, vertically' if align
            else 'align to sprocket hole, horizontally only' if hz
            else 'no alignment -- colour correction only')
    out = ['.... mode      : %s' % ('scene folders' if mode == 'mirror' else 'flat directory'),
           '.... sprocket  : %s' % what]
    if align or horizontal:
        r = roi if roi is not None else roiDefault(fmt)
        out.append('.... film      : %s' % FORMAT_NAMES[checkFormat(fmt)])
        out.append('.... search    : left %.3f right %.3f top %.3f bottom %.3f%s'
                   % (r[0], r[1], r[2], r[3], '' if roi is not None else '  (default)'))
        what = 'gap' if fmt == 'N8' else 'hole'
        if holeRef is not None:
            out.append('.... %-10s: centre y %.1f px, height %.0f px (measured)'
                       % (what, holeRef['center'], holeRef['size']))
        elif align:
            out.append('.... %-10s: not measured -- its centre goes to the image centre' % what)
        if horizontal and edgeRef is None:
            out.append('.... horizontal: OFF -- the normal position of the hole edge is not known')
    if frameRange is None:
        out.append('.... to process: %d images (all rewritten)' % len(tasks))
    else:
        out.append('.... to process: %d of %d images, frames %d-%d (rewritten; the others stay)'
                   % (frameRange[2], len(tasks), frameRange[0], frameRange[1]))
    for sc in scenes:
        where = ('%-24s' % sc['name']) if sc['name'] else ''
        base = sc['base']
        nolut = 'none -- alignment only' if (align or hz) else 'none -- copy only'
        if base is None and not sc['ranges']:
            out.append('.... LUT       : %s%s' % (where, nolut))
            continue
        if base is not None:
            note = (' (%d frames)' % sc['baseFrames']) if sc['ranges'] else ''
            out.append('.... LUT       : %s%s%s' % (where, base.describe(), note))
        for a, b, lut, n in sc['ranges']:
            if n:
                out.append('.... LUT %s: %s%s (%d frames)'
                           % ('%05d-%05d' % (a, b), where, lut.describe(), n))
        if base is None and sc['baseFrames']:
            out.append('.... note      : %s%d frames without LUT -- not colour-corrected'
                       % ((sc['name'] + '  ') if sc['name'] else '', sc['baseFrames']))
    hits = {}
    for sc in scenes:
        for a, b, lut, n in sc['ranges']:
            hits[(a, b, lut.path)] = hits.get((a, b, lut.path), 0) + n
    for (a, b, path), n in sorted(hits.items()):
        if n == 0:
            out.append('.... note      : range LUT %s matches no frame' % os.path.basename(path))
    for d in emptyDirs:
        out.append('.... note      : no images in %s (folder mirrored anyway)' % os.path.basename(d))
    for t in NOTES:
        out.append('.... note      : %s' % t)
    if stale:
        out.append('.... note      : %d older output file(s) belong to no input and stay as they are,'
                   % len(stale))
        out.append('                 e.g. %s' % stale[0])
    return out

def progressLine(done, total, seconds):
    fps = done / seconds if seconds > 0 else 0.0
    tLeft = (total - done) / fps if fps > 0 else 0
    tTot = total / fps if fps > 0 else 0
    fTime = time.strftime('%H:%M:%S', time.gmtime(tLeft))
    fTot = time.strftime('%H:%M:%S', time.gmtime(tTot))
    return (f'Images left: {total-done:>6} ({total:>6}) | '
            f'{fps:5.1f} fps | Time left: {fTime} ({fTot})')

def writeRunLog(outputDir, inputDir, mode, align, scenes, done, errors, stale, seconds,
                roi=None, frameRange=None, edgeRef=None, holeRef=None, fmt=FORMAT_DEFAULT):
    hz = edgeRef is not None
    doc = {
        'cineAlign': VERSION,
        'time': datetime.datetime.now().isoformat(timespec='seconds'),
        'input': os.path.abspath(inputDir),
        'output': os.path.abspath(outputDir),
        'mode': 'scene folders' if mode == 'mirror' else 'flat directory',
        'sprocket_align': bool(align or hz),
        'film_format': checkFormat(fmt),
        'vertical_align': ({'hole_center_px': round(float(holeRef['center']), 2),
                            'hole_size_px': round(float(holeRef['size']), 1)}
                           if align and holeRef is not None else bool(align)),
        'search_area': ([round(float(v), 4) for v in (roi if roi is not None else roiDefault(fmt))]
                        if (align or hz) else None),
        'horizontal_align': {'edge_ref_px': round(float(edgeRef), 2)} if hz else None,
        'frame_range': ({'from': frameRange[0], 'to': frameRange[1], 'frames': frameRange[2]}
                        if frameRange is not None else None),
        'processed': done - len(errors),
        'failed': len(errors),
        'seconds': round(seconds, 1),
        'stale_outputs_left': len(stale),
        'scenes': [{'scene': sc['name'] or '(flat)', 'frames': sc['frames'],
                    'lut': sc['base'].record() if sc['base'] is not None else None,
                    'lut_frames': sc['baseFrames'],
                    'range_luts': [{'from': a, 'to': b, 'frames': n, 'lut': lut.record()}
                                   for a, b, lut, n in sc['ranges'] if n]}
                   for sc in scenes],
    }
    if errors:
        doc['errors'] = [{'file': p, 'error': m} for p, m in errors]
    path = os.path.join(outputDir, RUN_LOG)
    try:
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=False)
            fh.write('\n')
        print('.... run log   : %s' % path)
    except OSError as e:
        print('.... WARNING   : run log not written (%s)' % e)

if __name__ == '__main__':

    print('***** cineAlign %s' % VERSION)
    print()

    inputDir = input("Set input directory ['%s'] > " % defaultDir)
    inputDir = inputDir or defaultDir

    if not os.path.isdir(inputDir):
        print("***** input directory does not exist. Exiting!")
        exit(0)

    outputDir = input("Select output dir ['%s'] > " % defaultOutput(inputDir))
    outputDir = resolveOutput(inputDir, outputDir or defaultOutput(inputDir))

    stored = loadAlign(inputDir)
    yn = 'y' if (stored['vertical'] if stored['vertical'] is not None else alignSprocket) else 'n'
    ans = input("Align vertically to sprocket hole? (y/n) ['%s'] > " % yn).strip().lower() or yn
    if ans not in ('y', 'n'):
        print("***** please answer y or n. Exiting!")
        exit(0)
    align = (ans == 'y')

    print()
    print('.... scanning input')

    try:
        try:
            tasks, scenes, emptyDirs, stale, mode = collectTasks(inputDir, outputDir, makeDirs=False)
        except LooseLayout as e:
            print()
            print('***** %s' % e)
            ans = input("Use only the %d frame(s) in the folder? (y/n) ['n'] > "
                        % e.frames).strip().lower() or 'n'
            if ans != 'y':
                print("***** nothing written. Exiting!")
                exit(0)
            tasks, scenes, emptyDirs, stale, mode = collectTasks(inputDir, outputDir, makeDirs=False,
                                                                 flatOnly=True)
    except (RuntimeError, ValueError, OSError) as e:
        print()
        print('***** %s' % e)
        exit(0)

    if not tasks:
        print("***** could not find any images. Exiting!")
        exit(0)

    roi = stored['roi']
    fmt = stored['format']
    horizontal = stored['horizontal']
    edgeRef = stored['edge_ref'] if horizontal else None
    holeRef = stored['hole_ref']
    if (align and holeRef is None) or (horizontal and edgeRef is None):
        print('.... measuring the normal position of the sprocket hole')
        ref, holes, edges, tried = measureRef([t[0] for t in tasks], roi, fmt=fmt)
        if holeRef is None:
            if ref['center'] is not None:
                holeRef = {'center': ref['center'], 'size': ref['size']}
            else:
                print('.... WARNING   : clean hole found in %d of %d frames only' % (holes, tried))
        if horizontal and edgeRef is None:
            edgeRef = ref['edge']
            if edgeRef is None:
                print('.... WARNING   : edge found in %d of %d frames only' % (edges, tried))
    hole = holeRef if align else None
    for line in summaryLines(tasks, scenes, emptyDirs, stale, mode, align, roi=roi,
                             horizontal=horizontal, edgeRef=edgeRef, holeRef=hole, fmt=fmt):
        print(line)
    for t in tasks:
        t += [align, roi, edgeRef, hole, fmt]

    have = countImages(OUTPUT_DIRS)
    if have:
        print()
        ans = input("%d frames already in %s -- are you sure? (y/n) ['n'] > "
                    % (have, outputDir)).strip().lower() or 'n'
        if ans != 'y':
            print("***** nothing written. Exiting!")
            exit(0)
    makeOutputDirs()

    print()

    pool    = ThreadPool()
    errors  = []
    done    = 0
    total   = len(tasks)
    pStart  = time_msec()

    for ok, imgPath, msg in pool.imap_unordered(processImage, tasks):

        done += 1
        if not ok:
            errors.append((imgPath, msg))

        delta = (time_msec() - pStart) / 1000
        if delta <= 0:
            continue

        print(progressLine(done, total, delta) + '   \r', end="")

    pool.close()
    pool.join()

    print()
    print()
    print('***** done: %d processed, %d failed' % (done - len(errors), len(errors)))

    writeRunLog(outputDir, inputDir, mode, align, scenes, done, errors, stale,
                (time_msec() - pStart) / 1000, roi=roi, edgeRef=edgeRef, holeRef=hole, fmt=fmt)

    if errors:
        print()
        print('***** failed files:')
        for imgPath, msg in errors:
            print('      %s  ->  %s' % (imgPath, msg))
