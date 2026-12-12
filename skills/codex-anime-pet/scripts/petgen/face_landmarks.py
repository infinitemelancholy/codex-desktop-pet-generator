"""Locate a frontal eye pair and mouth on a registered transparent cutout."""

import cv2
import numpy as np
from PIL import Image


def locate(recipe, compact):
    name = 'body' if compact else 'head'
    crop = next(part['crop'] for part in recipe['parts'] if part['id'] == name)
    with Image.open(recipe['front']) as sheet:
        rgba = np.asarray(sheet.crop(crop).convert('RGBA'))
    gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY).astype(np.float32)
    solid = rgba[:, :, 3] >= 128
    gray[~solid] = 255
    h, w = gray.shape

    # Compare two dark regions with both the bridge and the cheeks. Hair,
    # horns and the outline are often darker than the irises themselves.
    score = 0
    top, bottom = (.03, .4) if compact else (.43, .84)
    for gap in range(max(12, int(.18*w)), int(.46*w), max(1, w//64)):
        rows = np.arange(int(top*h), min(int(bottom*h), h-round(.4*gap)))
        if not len(rows):
            continue
        centers = np.arange(int(w*.42), int(w*.58))
        y, x = np.ix_(rows, centers)
        left, right = x-gap//2, x+gap//2
        cheek = y+round(.33*gap)
        dark = cv2.boxFilter(gray, -1, (round(.28*gap),)*2)
        light = cv2.boxFilter(gray, -1, (round(.16*gap),)*2)
        bridge = light[y+round(.18*gap), x]
        match = np.minimum(np.minimum(light[cheek, left], bridge)-dark[y, left],
                           np.minimum(light[cheek, right], bridge)-dark[y, right])
        match *= solid[y, left] & solid[y, right] & solid[cheek, left] & solid[cheek, right]
        j, i = np.unravel_index(match.argmax(), match.shape)
        if match[j, i] > score:
            score = match[j, i]
            cx, cy, span = int(centers[i]), int(rows[j]), gap
    if score < 36:
        return None

    # Lashes put the darkest band above the iris. Refine each pupil within
    # its own socket so large highlights don't move the entire face.
    cy += round((-.025 if compact else .085)*span)
    yy = round(.07*span)
    if cy <= yy or not solid[cy, cx]:
        return None
    eyes = []
    for x in (cx-span//2, cx+span//2):
        r = round(.27*span)
        band = gray[cy-yy:cy+yy+1, x-r:x+r+1].mean(axis=0)
        weight = np.maximum(0, 180-band)
        if not weight.sum():
            return None
        eyes.append(round(np.average(np.arange(x-r, x+r+1), weights=weight)))
    lx, rx = eyes
    span = rx-lx
    if span < 12:
        return None
    cx = (lx+rx)//2

    # A lip is a short horizontal stroke surrounded by opaque pixels.
    # Keep a margin below it to exclude the far stronger chin contour.
    r = round(.43*span)
    region = gray[:, cx-r:cx+r+1]
    ridge = cv2.GaussianBlur(region, (1, 0), 1, sigmaY=.06*span)-region
    reach = round(.12*span)
    rows = np.arange(cy+round(.26*span), min(cy+round(.8*span), h-reach))
    if not len(rows):
        return None
    response = np.maximum(ridge[rows, r-reach:r+reach+1], 0).mean(axis=1)
    response *= solid[rows+reach, cx] & solid[rows, cx]
    if response.max() < 12:
        return None
    my = int(rows[response.argmax()])
    stroke = ridge[my-round(.06*span):my+round(.03*span)+1].max(axis=0)
    cols = np.flatnonzero(stroke > 18)
    if len(cols) < span*.10 or cols[0] >= r or cols[-1] <= r:
        return None
    lo, hi = np.percentile(cols, (3, 97))
    mx = cx+round((lo+hi)/2)-r
    if abs(mx-cx) > .10*span:
        return None
    ex, ey = (.21, .24) if compact else (.33, .25)
    return [lx, cy, rx, cy, mx, my, round(ex*span), round(ey*span), round((hi-lo)/2)+2]
