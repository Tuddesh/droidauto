#!/usr/bin/env python3
"""Estimate fixed auxiliary camera centers from a stationary ChArUco board.

The calibrated wrist camera anchors the board to the robot base. Each ZED is
captured in turn while the board stays fixed. The script only reads arm feedback.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from auto_reset.calibration.buffer import load_hand_eye
from auto_reset.calibration.hand_eye import CharucoObservation
from auto_reset.hardware import DroidRobot, ZedWristCamera
from auto_reset.io import StationConfig
from scene.transforms import pose_to_transform, transform


ROOT = Path(__file__).resolve().parents[1]
AUXILIARY_SERIALS = ("37350985", "36264929")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_config = ROOT / "configs/station.local.json"
    parser.add_argument("--config", type=Path, default=local_config if local_config.exists()
                        else ROOT / "configs/station.example.json")
    parser.add_argument("--apply", action="store_true", help="Offer to write the measured centers to CONFIG after review")
    args = parser.parse_args()
    directory = ROOT / "runs/calibration/auxiliary_cameras" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    try:
        station = StationConfig(args.config)
        config_text = station.path.read_text()
        wrist_serial = str(station.camera["serial"])
        if wrist_serial in AUXILIARY_SERIALS:
            raise ValueError(f"{wrist_serial} is an auxiliary camera. Select a station config with the wrist camera.")
        if "tool_left_camera_pose" in station.camera:
            tool_left = pose_to_transform(station.camera["tool_left_camera_pose"])
        else:
            tool_left = load_hand_eye(station.resolve(station.camera["hand_eye_file"]), wrist_serial, "left")
        if np.allclose(tool_left, np.eye(4)):
            raise ValueError("A measured wrist camera mount is required")

        # Match the 30 mm / 22 mm board against the shape and layout variants
        # already used for wrist calibration. Reuse the same match for all eyes.
        board_models = [
            CharucoObservation(columns, rows, legacy=legacy, min_corners=6, max_rms_px=float("inf"))
            for columns, rows in ((12, 9), (9, 12)) for legacy in (True, False)
        ]
        exposure_detector = cv2.aruco.ArucoDetector(board_models[0].board.getDictionary())
        print("Keep the ChArUco board fixed and visible from the wrist and both auxiliary cameras.")
        print("Position the wrist beforehand and leave DROID feedback running.")
        if input("Enter to capture all three cameras, or q to cancel> ").strip().lower() in ("q", "quit"):
            return 0
        directory.mkdir(parents=True)
        print(f"Capture directory: {directory}", flush=True)
        report = {"station_config": str(station.path), "reference_frame": "base",
                  "auxiliary_camera_centers_m": {}, "cameras": {}}
        for serial in (wrist_serial, *AUXILIARY_SERIALS):
            wrist = serial == wrist_serial
            print(f"Capturing ZED {serial}...", flush=True)
            with ZedWristCamera(serial, "left" if wrist else "stereo",
                                resolution="HD720" if wrist else "HD2K") as camera:
                camera.aruco_detector = exposure_detector
                camera.exposure_directory = directory / "exposure" / serial
                if not wrist:
                    camera.exposure_score = lambda frame: (
                        fit["corner_count"] if (fit := board_models[0].detect(frame)[1])["accepted"] else 0
                    )
                if wrist:
                    with DroidRobot(station.data["robot_endpoint"]) as robot:
                        before = robot.require_stationary()
                        frames = [camera.capture()]
                        after = robot.require_stationary()
                        if np.max(np.abs(after.joints - before.joints)) > 0.005:
                            raise RuntimeError("The arm moved during the wrist capture. Hold it still and retry.")
                    report["wrist_state"] = {"timestamp_s": after.timestamp_s, "joints_rad": after.joints.tolist(),
                                             "base_tool": after.tool_pose.tolist(), "tool_left_camera": tool_left.tolist()}
                else:
                    frames = camera.capture_pair()
                    left_right = transform(frames[1].left_camera_eye)
                    baseline = np.linalg.norm(left_right[:3, 3])
                    if baseline <= 0:
                        raise ValueError(f"{serial} has no usable stereo baseline")
                    camera_midpoint = np.r_[left_right[:3, 3] / 2, 1.0]

            camera_report = report["cameras"][serial] = {"exposure": frames[0].image_settings, "eyes": {}}
            center_estimates = []
            for frame in frames:
                matches = [(model, *model.detect(frame)) for model in board_models]
                model, annotated, fit = max(matches, key=lambda match: (
                    match[2]["accepted"], match[2]["corner_count"], -match[2].get("reprojection_rms_px", float("inf")),
                ))
                original_path = directory / f"{serial}_{frame.view}.png"
                review_path = directory / f"{serial}_{frame.view}_fit.png"
                if not cv2.imwrite(str(original_path), cv2.cvtColor(frame.image_rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Could not save {original_path}")
                if not cv2.imwrite(str(review_path), annotated):
                    raise OSError(f"Could not save {review_path}")
                fit.update(image=original_path.name, review_image=review_path.name, timestamp_s=frame.timestamp_s)
                camera_report["eyes"][frame.view] = fit
                print(f"  {frame.view}: {fit['reason']} ({review_path.name})", flush=True)
                if not fit["accepted"]:
                    continue
                eye_board = transform(fit["camera_board"])
                if wrist:
                    base_board = after.tool_pose @ tool_left @ eye_board
                    report["base_board"] = base_board.tolist()
                    report["board"] = model.specification
                    board_models = [model]
                else:
                    base_eye = base_board @ np.linalg.inv(eye_board)
                    eye_left = np.linalg.inv(left_right) if frame.view == "right" else np.eye(4)
                    center_estimates.append((base_eye @ eye_left @ camera_midpoint)[:3])
                    fit["base_camera"] = base_eye.tolist()
            if (wrist and "base_board" not in report) or (not wrist and not center_estimates):
                raise ValueError(f"No usable ChArUco fit for {serial}. Check its saved images and reposition the board.")
            if not wrist:
                center = np.mean(center_estimates, axis=0)
                report["auxiliary_camera_centers_m"][serial] = center.tolist()
                print(f"  Sphere center [x, y, z] in base mm: {np.round(center * 1000, 1).tolist()}")
                if len(center_estimates) == 2:
                    separation = np.linalg.norm(center_estimates[0] - center_estimates[1])
                    camera_report["center_disagreement_m"] = float(separation)
                    print(f"  Stereo midpoint estimates differ by {separation * 1000:.1f} mm")

        result_path = directory / "calibration.json"
        result_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {result_path}. Review the annotated images and center estimates.")
        if args.apply and input(f"Apply both centers to {station.path}? [y/N] ").strip().lower() == "y":
            config = json.loads(config_text)
            config["ik"].setdefault("auxiliary_camera_centers_m", {}).update(report["auxiliary_camera_centers_m"])
            payload = json.dumps(config, indent=2, allow_nan=False) + "\n"
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=station.path.parent, delete=False) as out:
                    temporary = Path(out.name)
                    out.write(payload)
                if station.path.read_text() != config_text:
                    raise RuntimeError("The station config changed during capture. Saved results are still available.")
                temporary.chmod(station.path.stat().st_mode & 0o777)
                temporary.replace(station.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f"Applied both centers to {station.path}")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nCalibration cancelled.")
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
