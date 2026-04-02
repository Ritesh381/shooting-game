"""
Pink Tracker — Phase 2 Test Script
====================================
Visual validation that the pink ring detection works correctly.

Two modes:
  1. IMAGE MODE:  Tests detection against all gun-pic-*.jpg reference images
  2. LIVE MODE:   Opens the webcam and tracks the pink ring in real-time

Usage:
  python3 pink_tracker.py              # Live webcam mode
  python3 pink_tracker.py --images     # Test against reference images
  python3 pink_tracker.py --both       # Run images first, then live

Test Gate (from implementation plan):
  ✅ Shows correct bounding box on all 6 gun angles
  ✅ Visual feedback loop proves tracking in various lighting conditions

Controls (live mode):
  Q / ESC  — Quit
  M        — Toggle HSV mask window
  D        — Toggle debug contours/bounding boxes
"""

import sys
import os
import glob
import cv2
from camera import Camera
from detection import PinkDetector
from utils import config

# Force debug overlays on for this test script
config.DEBUG_SHOW_CONTOURS = True


def test_images():
    """Test detection against all gun-assets/*.jpg reference images."""
    image_dir = os.path.join(os.path.dirname(__file__), "gun-assets")
    image_paths = sorted(glob.glob(os.path.join(image_dir, "gun-pic-*.jpg")))

    if not image_paths:
        print(f"[ERROR] No gun-pic-*.jpg found in {image_dir}")
        return

    detector = PinkDetector()

    print(f"\n{'='*60}")
    print(f"  PINK DETECTION — IMAGE TEST ({len(image_paths)} images)")
    print(f"{'='*60}")
    print(f"  Controls: SPACE=next, Q=quit\n")

    results = []
    for i, path in enumerate(image_paths):
        filename = os.path.basename(path)
        frame = cv2.imread(path)
        if frame is None:
            print(f"  [{i+1}] {filename}: ❌ COULD NOT LOAD")
            results.append((filename, False, 0, 0, 0))
            continue

        # Mirror-flip to match webcam behavior
        frame = cv2.flip(frame, 1)

        cx, cy, found = detector.detect(frame)

        # Get contour area for reporting
        area = 0
        if found and detector._debug_mask is not None:
            contours, _ = cv2.findContours(
                detector._debug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            valid = [c for c in contours if cv2.contourArea(c) >= config.MIN_CONTOUR_AREA]
            if valid:
                area = int(cv2.contourArea(max(valid, key=cv2.contourArea)))

        status = "✅ FOUND" if found else "❌ LOST"
        print(f"  [{i+1}] {filename}: {status}  pos=({cx},{cy})  area={area}px²")
        results.append((filename, found, cx, cy, area))

        # Draw debug overlays
        annotated = detector.draw_debug(frame.copy(), cx, cy, found)

        # Add filename label
        cv2.putText(
            annotated,
            f"[{i+1}/{len(image_paths)}] {filename}",
            (10, annotated.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

        # Show mask side-by-side
        mask = detector.get_debug_mask()
        if mask is not None:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            # Resize mask to match frame if needed
            if mask_bgr.shape[:2] != annotated.shape[:2]:
                mask_bgr = cv2.resize(mask_bgr, (annotated.shape[1], annotated.shape[0]))
            combined = cv2.hconcat([annotated, mask_bgr])
        else:
            combined = annotated

        # Scale down for display if too wide
        max_width = 1400
        if combined.shape[1] > max_width:
            scale = max_width / combined.shape[1]
            combined = cv2.resize(combined, None, fx=scale, fy=scale)

        cv2.imshow("Pink Detection Test — Image Mode", combined)

        key = cv2.waitKey(0) & 0xFF
        if key == ord("q") or key == 27:  # Q or ESC
            break

    # Summary
    detected = sum(1 for _, found, *_ in results if found)
    print(f"\n{'='*60}")
    print(f"  RESULTS: {detected}/{len(results)} images detected")
    print(f"{'='*60}\n")

    cv2.destroyAllWindows()
    return detected == len(results)


def test_live():
    """Live webcam tracking with debug overlays."""
    print(f"\n{'='*60}")
    print(f"  PINK DETECTION — LIVE WEBCAM MODE")
    print(f"{'='*60}")
    print(f"  Controls: Q=quit, M=toggle mask, D=toggle contours\n")

    camera = Camera()
    detector = PinkDetector()
    show_mask = True
    show_contours = True

    # FPS tracking
    fps_counter = 0
    fps_timer = cv2.getTickCount()
    fps_display = 0.0

    try:
        while True:
            frame = camera.read_frame()
            if frame is None:
                print("[ERROR] Frame capture failed")
                break

            # Run detection
            config.DEBUG_SHOW_CONTOURS = show_contours
            cx, cy, found = detector.detect(frame)

            # Draw debug overlays
            annotated = detector.draw_debug(frame.copy(), cx, cy, found)

            # FPS calculation
            fps_counter += 1
            elapsed = (cv2.getTickCount() - fps_timer) / cv2.getTickFrequency()
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_timer = cv2.getTickCount()

            cv2.putText(
                annotated,
                f"FPS: {fps_display:.1f}",
                (annotated.shape[1] - 150, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            # Show mask window if toggled on
            if show_mask:
                mask = detector.get_debug_mask()
                if mask is not None:
                    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    # Scale mask to a smaller preview
                    preview_h = annotated.shape[0] // 3
                    preview_w = annotated.shape[1] // 3
                    mask_preview = cv2.resize(mask_bgr, (preview_w, preview_h))

                    # Overlay mask preview in top-right corner
                    y_off = 50
                    x_off = annotated.shape[1] - preview_w - 10
                    annotated[y_off:y_off + preview_h, x_off:x_off + preview_w] = mask_preview

                    # Border around preview
                    cv2.rectangle(
                        annotated,
                        (x_off - 1, y_off - 1),
                        (x_off + preview_w, y_off + preview_h),
                        (100, 100, 100),
                        1,
                    )
                    cv2.putText(
                        annotated,
                        "HSV Mask",
                        (x_off, y_off - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (150, 150, 150),
                        1,
                    )

            cv2.imshow("Pink Detection Test — Live Mode", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("m"):
                show_mask = not show_mask
                print(f"  Mask preview: {'ON' if show_mask else 'OFF'}")
            elif key == ord("d"):
                show_contours = not show_contours
                print(f"  Debug contours: {'ON' if show_contours else 'OFF'}")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("[pink_tracker] Cleanup complete")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else None

    if mode == "--images":
        test_images()
    elif mode == "--both":
        test_images()
        test_live()
    else:
        # Default: live webcam mode
        test_live()
