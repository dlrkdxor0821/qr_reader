#!/usr/bin/env python3
"""
QR 코드를 이미지 파일 또는 웹캠에서 읽어 텍스트로 출력합니다.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys


def _prepare_opencv_qt_fonts() -> None:
    """opencv-python 번들 Qt는 폰트 디렉터리가 비어 있으면 QFontDatabase 경고를 반복 출력한다."""
    if not sys.platform.startswith("linux"):
        return
    spec = importlib.util.find_spec("cv2")
    if spec is None or not spec.origin:
        return
    font_dir = pathlib.Path(spec.origin).resolve().parent / "qt" / "fonts"
    dejavu = pathlib.Path("/usr/share/fonts/truetype/dejavu")
    if not dejavu.is_dir():
        return
    try:
        font_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    if any(font_dir.iterdir()):
        return
    for ttf in sorted(dejavu.glob("*.ttf")):
        link = font_dir / ttf.name
        try:
            link.symlink_to(ttf)
        except OSError:
            break


_prepare_opencv_qt_fonts()

import cv2
import numpy as np


def decode_qr_bgr(
    detector: cv2.QRCodeDetector,
    frame: cv2.typing.MatLike,
) -> tuple[str | None, object | None]:
    """BGR 이미지에서 QR을 디코딩. (데이터, 꼭짓점 배열) 반환. 여러 개면 줄바꿈으로 합침."""
    ok, infos, points, _ = detector.detectAndDecodeMulti(frame)
    if ok and infos:
        parts = [s for s in infos if s]
        if parts:
            return "\n".join(parts), points
    data, bbox, _ = detector.detectAndDecode(frame)
    if data:
        return data, bbox
    return None, None


def draw_qr_boxes(frame: cv2.typing.MatLike, bbox: object | None) -> None:
    if bbox is None:
        return
    pts = np.asarray(bbox, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts[np.newaxis, ...]
    for i in range(pts.shape[0]):
        p = pts[i].astype(int)
        cv2.polylines(frame, [p], True, (0, 255, 0), 2)


def run_file(path: str) -> int:
    img = cv2.imread(path)
    if img is None:
        print(f"이미지를 열 수 없습니다: {path}", file=sys.stderr)
        return 1
    detector = cv2.QRCodeDetector()
    data, _ = decode_qr_bgr(detector, img)
    if data:
        print(data)
        return 0
    print("QR 코드를 찾지 못했습니다.", file=sys.stderr)
    return 1


def _mean_brightness(frame: cv2.typing.MatLike) -> float:
    return float(np.mean(frame))


def open_camera(device: int, prefer_mjpeg: bool) -> cv2.VideoCapture | None:
    """Linux에서 V4L2 + (선택) MJPEG로 검은 화면을 줄이고, 몇 프레임 워밍업한다."""
    api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(device, api)
    if not cap.isOpened():
        cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except OSError:
        pass
    if prefer_mjpeg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(20):
        cap.grab()
    return cap


def run_camera(device: int, mirror: bool, prefer_mjpeg: bool) -> int:
    # ASCII만 사용: 일부 WM/폰트에서 유니코드 제목이 "?"로 깨짐
    window = "QR Reader [q=quit]"

    cap = open_camera(device, prefer_mjpeg=prefer_mjpeg)
    if cap is None:
        print(f"카메라를 열 수 없습니다 (장치 {device}).", file=sys.stderr)
        return 1

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        print("첫 프레임을 읽지 못했습니다.", file=sys.stderr)
        return 1

    # 검은 화면이면 MJPEG로 한 번 더 시도 (일부 카메라)
    if not prefer_mjpeg and _mean_brightness(frame) < 3.0:
        cap.release()
        cap = open_camera(device, prefer_mjpeg=True)
        if cap is None:
            print(f"카메라를 열 수 없습니다 (장치 {device}).", file=sys.stderr)
            return 1
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            print("MJPEG 재시도 후 프레임을 읽지 못했습니다.", file=sys.stderr)
            return 1

    detector = cv2.QRCodeDetector()
    last_data: str | None = None

    try:
        while True:
            display = cv2.flip(frame, 1) if mirror else frame

            data, bbox = decode_qr_bgr(detector, display)
            draw_qr_boxes(display, bbox)

            if data and data != last_data:
                print(data, flush=True)
                last_data = data

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                print("프레임을 읽지 못했습니다.", file=sys.stderr)
                return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QR 코드 값 읽기 (이미지 파일 또는 웹캠)",
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="이미지 경로 (생략 시 웹캠)",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="웹캠 장치 번호 (기본: 0)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="웹캠 좌우 반전 끄기",
    )
    parser.add_argument(
        "--mjpeg",
        action="store_true",
        help="처음부터 MJPEG로 캡처 (검은 화면일 때 시도)",
    )
    args = parser.parse_args()

    if args.image:
        sys.exit(run_file(args.image))
    sys.exit(
        run_camera(
            args.device,
            mirror=not args.no_mirror,
            prefer_mjpeg=args.mjpeg,
        ),
    )


if __name__ == "__main__":
    main()
