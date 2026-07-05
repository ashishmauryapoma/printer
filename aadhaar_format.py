#!/usr/bin/env python3
"""
aadhaar_format.py

Takes a front and back photo of an Aadhaar card, automatically detects
and straightens the card in each photo, then places both on a clean
white A4 page (2480x3508 px @ 300 DPI) ready to print.

Usage:
    python3 aadhaar_format.py front.jpg back.jpg -o output.png

If automatic edge detection fails on a photo (e.g. background is too
similar to the card, or the card fills the whole frame already), the
script falls back to using the full image as-is, so you still get a
usable result -- just re-check that output visually.
"""

import sys
import argparse
import numpy as np
import cv2
from PIL import Image

# ---- A4 canvas @ 300 DPI ----
PAGE_W, PAGE_H = 2480, 3508

# ---- Layout ----
SIDE_MARGIN = 220      # left/right margin in px
TOP_MARGIN = 260        # top margin in px
GAP_BETWEEN_CARDS = 160  # vertical gap between front & back
CARD_ASPECT = 85.6 / 54.0  # standard ID card ratio (width / height)


def order_points(pts):
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]        # top-left (smallest x+y)
    rect[2] = pts[np.argmax(s)]        # bottom-right (largest x+y)
    rect[1] = pts[np.argmin(diff)]     # top-right (smallest y-x)
    rect[3] = pts[np.argmax(diff)]     # bottom-left (largest y-x)
    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def detect_and_straighten(image_path):
    """Detect the card boundary, correct perspective, return a cropped,
    straightened BGR image. Falls back to the original image if no
    confident quadrilateral is found."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    orig = img.copy()
    h, w = img.shape[:2]

    # Downscale for faster / more stable edge detection
    scale = 1000.0 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    edged = cv2.Canny(gray, 40, 120)
    edged = cv2.dilate(edged, np.ones((3, 3), np.uint8), iterations=2)
    edged = cv2.erode(edged, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    card_contour = None
    small_area = small.shape[0] * small.shape[1]

    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.25 * small_area:
            continue  # too small to be the card
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            card_contour = approx
            break
        # if not exactly 4 points, use the minimum-area rectangle instead
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        card_contour = box.astype("float32").reshape(4, 1, 2)
        break

    if card_contour is None:
        # Fallback: use the whole image, no straightening needed/possible
        return orig

    pts = card_contour.reshape(4, 2).astype("float32") / scale
    warped = four_point_transform(orig, pts)

    # Sanity check: if the warped result is absurdly small or degenerate,
    # fall back to the original image instead of returning garbage.
    if warped.shape[0] < 50 or warped.shape[1] < 50:
        return orig

    # If the card came out portrait (taller than wide) but Aadhaar cards
    # are landscape, rotate it.
    wh, ww = warped.shape[:2]
    if wh > ww:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    return warped


def cv2_to_pil(cv_img):
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def build_a4(front_cv, back_cv, output_path):
    front = cv2_to_pil(front_cv)
    back = cv2_to_pil(back_cv)

    card_w = PAGE_W - 2 * SIDE_MARGIN
    card_h = int(card_w / CARD_ASPECT)

    front_resized = front.resize((card_w, card_h), Image.LANCZOS)
    back_resized = back.resize((card_w, card_h), Image.LANCZOS)

    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")

    x = (PAGE_W - card_w) // 2
    y_front = TOP_MARGIN
    y_back = y_front + card_h + GAP_BETWEEN_CARDS

    page.paste(front_resized, (x, y_front))
    page.paste(back_resized, (x, y_back))

    page.save(output_path, dpi=(300, 300), quality=95)
    print(f"Saved: {output_path}  ({PAGE_W}x{PAGE_H}px, 300 DPI)")


def main():
    parser = argparse.ArgumentParser(description="Format Aadhaar front/back photos onto an A4 page.")
    parser.add_argument("front", help="Path to front side photo")
    parser.add_argument("back", help="Path to back side photo")
    parser.add_argument("-o", "--output", default="aadhaar_a4.png", help="Output file path")
    args = parser.parse_args()

    print("Processing front side...")
    front_cv = detect_and_straighten(args.front)
    print("Processing back side...")
    back_cv = detect_and_straighten(args.back)

    build_a4(front_cv, back_cv, args.output)


if __name__ == "__main__":
    main()
