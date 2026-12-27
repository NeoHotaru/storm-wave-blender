"""EXR -> JPG as a camera would show it (no film haze): python shot.py in.exr out.jpg [exposure=1.25] [x0,y0,x1,y1 in 0..1] [scale]"""

import os, sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2, numpy as np

im = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32)
e = float(sys.argv[3]) if len(sys.argv) > 3 else 1.25
if len(sys.argv) > 4:
    h, w = im.shape[:2]
    x0, y0, x1, y1 = map(float, sys.argv[4].split(","))
    im = im[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
if len(sys.argv) > 5:
    im = cv2.resize(im, None, fx=float(sys.argv[5]), fy=float(sys.argv[5]), interpolation=cv2.INTER_CUBIC)
im = np.clip(im * e, 0, None)
im = np.where(im > 0.8, 0.8 + 0.2 * (1 - np.exp(-(im - 0.8) / 0.2)), im)
s = np.where(im <= 0.0031308, im * 12.92, 1.055 * np.maximum(im, 1e-6) ** (1 / 2.4) - 0.055)
cv2.imwrite(sys.argv[2], np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8), [1, 94])
