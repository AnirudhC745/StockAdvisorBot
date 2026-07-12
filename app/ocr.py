"""Offline text recognition for portfolio screenshots using Apple's Vision framework.

No network or API key needed -- everything runs on-device.
"""

from pathlib import Path

import Quartz
import Vision
from Foundation import NSURL


def ocr_image(path: str | Path) -> list[dict]:
    """OCR an image file and return text observations with normalized positions.

    Each observation is {"text", "x", "y", "w", "h"} where x/y/w/h are in
    Vision's normalized coordinates (origin at bottom-left of the image).
    """
    url = NSURL.fileURLWithPath_(str(path))
    source = Quartz.CGImageSourceCreateWithURL(url, None)
    if source is None:
        raise ValueError(f"Could not read image: {path}")
    cg_image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    if cg_image is None:
        raise ValueError(f"Could not decode image: {path}")

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(False)

    success, error = handler.performRequests_error_([request], None)
    if not success:
        raise RuntimeError(f"Text recognition failed: {error}")

    observations = []
    for obs in request.results() or []:
        candidates = obs.topCandidates_(1)
        if not candidates:
            continue
        bbox = obs.boundingBox()
        observations.append(
            {
                "text": str(candidates[0].string()),
                "x": float(bbox.origin.x),
                "y": float(bbox.origin.y),
                "w": float(bbox.size.width),
                "h": float(bbox.size.height),
            }
        )
    return observations
