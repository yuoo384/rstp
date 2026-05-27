"""
RTSP 스트리밍 + YOLOv8 소형 객체 인식 파이프라인
=================================================
멀티 스레딩 기반 생산자-소비자(Producer-Consumer) 패턴 적용
- Producer Thread (VideoGet): RTSP 프레임 수신 전담
- Consumer / Main Thread: YOLOv8 추론 + 시각화
"""

import cv2
import time
import signal
import threading
import numpy as np
from ultralytics import YOLO

# ── 전역 종료 플래그 (signal 핸들러용) ──
_shutdown_flag = threading.Event()


# ============================================================
# 1. RTSP 수신부 — Producer Thread (VideoGet 클래스)
# ============================================================
class VideoGet:
    """
    데몬 스레드에서 RTSP 스트림의 프레임을 지속적으로 읽어오는 클래스.
    - 내부 버퍼를 최소화(BUFFERSIZE=1)하여 지연 프레임 누적을 차단한다.
    - Queue/List에 누적하지 않고, self.frame에 최신 프레임만 덮어쓴다.
    - 네트워크 단절 시 자동 재연결 로직을 포함한다.
    """

    def __init__(self, src: str, reconnect_delay: float = 3.0):
        """
        Args:
            src: RTSP 스트림 URL (예: rtsp://192.168.0.10:8554/live.sdp)
            reconnect_delay: 재연결 시도 간 대기 시간(초)
        """
        self.src = src
        self.reconnect_delay = reconnect_delay

        # ── 상태 변수 ──
        self.frame = None           # 가장 최신 프레임만 보관 (덮어쓰기 방식)
        self.grabbed = False        # 프레임 읽기 성공 여부
        self.stopped = False        # 스레드 종료 플래그
        self.connected = False      # 연결 상태 플래그
        self.lock = threading.Lock()  # 프레임 읽기/쓰기 동기화용 Lock

        # ── 최초 연결 시도 ──
        self.cap = self._connect()

    def _connect(self) -> cv2.VideoCapture:
        """
        RTSP 스트림에 연결하고 VideoCapture 객체를 반환한다.
        버퍼 크기를 1로 설정해 내부 프레임 큐잉을 최소화한다.
        """
        print(f"[VideoGet] RTSP 스트림 연결 시도: {self.src}")

        # ── FFMPEG 옵션 설정 ──
        # RTSP_TRANSPORT=tcp: UDP 대신 TCP 사용 → 패킷 손실 방지, H.264 디코딩 에러 해결
        # TIMEOUT: 연결 타임아웃 설정 (마이크로초 단위)
        import os
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|analyzeduration;2000000|probesize;1000000"

        cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)

        # ── 내부 버퍼 최소화: 항상 최신 프레임만 유지 ──
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if cap.isOpened():
            self.connected = True
            print("[VideoGet] ✅ 스트림 연결 성공")
        else:
            self.connected = False
            print("[VideoGet] ❌ 스트림 연결 실패")

        return cap

    def start(self) -> "VideoGet":
        """데몬 스레드를 시작한다. 메인 프로세스 종료 시 자동으로 함께 종료된다."""
        thread = threading.Thread(target=self._update, daemon=True)
        thread.start()
        return self

    def _update(self):
        """
        무한 루프를 돌며 프레임을 읽어온다.
        - 성공 시: self.frame에 최신 프레임을 덮어쓴다(Overwrite).
        - 실패 시: 예외를 잡고 재연결을 시도한다.
        """
        while not self.stopped:
            try:
                if not self.cap.isOpened():
                    # ── 연결이 끊긴 경우 재연결 시도 ──
                    self._reconnect()
                    continue

                grabbed, frame = self.cap.read()

                if not grabbed:
                    # ── 프레임 읽기 실패 → 재연결 ──
                    print("[VideoGet] ⚠️  프레임 읽기 실패, 재연결 시도...")
                    self.connected = False
                    self._reconnect()
                    continue

                # ── 핵심: 단일 인스턴스 변수에 최신 프레임만 덮어쓰기 ──
                with self.lock:
                    self.frame = frame
                    self.grabbed = True
                    self.connected = True

            except Exception as e:
                print(f"[VideoGet] ❌ 예외 발생: {e}")
                self.connected = False
                self._reconnect()

    def _reconnect(self):
        """연결 해제 후 일정 시간 대기한 뒤 재연결을 시도한다."""
        try:
            self.cap.release()
        except Exception:
            pass

        print(f"[VideoGet] 🔄 {self.reconnect_delay}초 후 재연결 시도...")
        time.sleep(self.reconnect_delay)

        if not self.stopped:
            self.cap = self._connect()

    def read(self):
        """
        메인 스레드에서 호출하여 가장 최신 프레임을 비동기적으로 가져온다.
        Lock을 사용해 스레드 간 데이터 경합을 방지한다.
        """
        with self.lock:
            return self.grabbed, self.frame.copy() if self.frame is not None else None

    def stop(self):
        """스레드 종료 플래그를 설정하고, VideoCapture 자원을 해제한다."""
        self.stopped = True
        try:
            self.cap.release()
        except Exception:
            pass
        print("[VideoGet] 🛑 스트림 수신 스레드 종료")


# ============================================================
# 2. 추론 및 시각화부 — Consumer / Main Thread
# ============================================================
class ObjectDetector:
    """
    YOLOv8 모델을 로드하고 프레임에 대해 추론을 수행하는 클래스.
    소형 객체 인식을 위해 입력 이미지 해상도를 높게 유지한다.
    """

    def __init__(self, model_path: str = "yolov8n.pt", imgsz: int = 1280, conf: float = 0.25):
        """
        Args:
            model_path: YOLOv8 모델 가중치 경로
            imgsz: 추론 시 입력 이미지 크기 (클수록 소형 객체 인식에 유리)
            conf: 최소 신뢰도 임계값
        """
        print(f"[Detector] YOLOv8 모델 로딩: {model_path}")
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        print(f"[Detector] ✅ 모델 로드 완료 (imgsz={imgsz}, conf={conf})")

    def detect(self, frame: np.ndarray):
        """
        프레임에 대해 YOLOv8 추론을 수행한다.
        - imgsz를 크게 설정하여 소형 객체의 정보 손실을 최소화한다.
        - verbose=False로 콘솔 출력을 억제한다.
        """
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False,
        )
        return results[0] if results else None


class Visualizer:
    """
    추론 결과를 프레임 위에 시각화하는 클래스.
    Bounding Box, 클래스 이름, 신뢰도, FPS, 지연 시간을 오버레이한다.
    """

    # ── 시각화 색상 팔레트 ──
    BOX_COLOR = (0, 255, 0)       # 바운딩 박스: 초록
    TEXT_BG = (0, 0, 0)           # 텍스트 배경: 검정
    TEXT_COLOR = (255, 255, 255)  # 텍스트: 흰색
    INFO_COLOR = (0, 200, 255)   # 상단 정보 표시: 주황

    @staticmethod
    def draw(frame: np.ndarray, result, fps: float, latency_ms: float) -> np.ndarray:
        """
        프레임에 추론 결과와 성능 정보를 그려 넣는다.
        Args:
            frame: 원본 프레임
            result: YOLOv8 추론 결과 객체
            fps: 현재 FPS
            latency_ms: 추론 지연 시간(ms)
        Returns:
            시각화가 완료된 프레임
        """
        annotated = frame.copy()

        if result is not None and result.boxes is not None:
            boxes = result.boxes
            for box in boxes:
                # ── 바운딩 박스 좌표 추출 ──
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]

                # ── 바운딩 박스 그리기 ──
                cv2.rectangle(annotated, (x1, y1), (x2, y2), Visualizer.BOX_COLOR, 2)

                # ── 클래스명 + 신뢰도 라벨 ──
                label = f"{cls_name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), Visualizer.TEXT_BG, -1)
                cv2.putText(
                    annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, Visualizer.TEXT_COLOR, 1, cv2.LINE_AA
                )

        # ── 상단 정보 패널: FPS + Latency + 객체 수 ──
        obj_count = len(result.boxes) if result is not None and result.boxes is not None else 0
        info_lines = [
            f"FPS: {fps:.1f}",
            f"Latency: {latency_ms:.1f} ms",
            f"Objects: {obj_count}",
        ]
        # 반투명 배경 바
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (280, 30 * len(info_lines) + 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

        for i, line in enumerate(info_lines):
            cv2.putText(
                annotated, line, (10, 25 + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, Visualizer.INFO_COLOR, 2, cv2.LINE_AA
            )

        return annotated


# ============================================================
# 3. 메인 파이프라인 실행
# ============================================================
def _check_window_closed(window_name: str) -> bool:
    """
    OpenCV 윈도우가 사용자에 의해 닫혔는지(X 버튼) 확인한다.
    WND_PROP_VISIBLE가 0 이하이면 윈도우가 닫힌 것으로 판단한다.
    """
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main():
    # ────────────────────────────────────────────
    # 설정값 (필요에 따라 수정)
    # ────────────────────────────────────────────
    RTSP_URL = "rtsp://10.0.32.197:8554/live.sdp"    # 아이폰 RTSP 스트림 URL
    MODEL_PATH = "yolov8n.pt"                         # YOLOv8 모델 (n/s/m/l/x)
    IMGSZ = 1280                                      # 추론 해상도 (소형 객체 → 크게 설정)
    CONF_THRESHOLD = 0.25                              # 최소 신뢰도
    WINDOW_NAME = "RTSP + YOLOv8 Pipeline"

    # ── Ctrl+C (SIGINT) 시그널 핸들러 등록 ──
    # macOS에서 waitKey가 키 입력을 놓칠 수 있으므로 signal로 보완
    def _signal_handler(sig, frame_info):
        print("\n[Main] ⚠️  Ctrl+C 수신 → 종료 플래그 설정")
        _shutdown_flag.set()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ────────────────────────────────────────────
    # 모듈 초기화
    # ────────────────────────────────────────────
    video_getter = VideoGet(src=RTSP_URL).start()  # 생산자 스레드 시작
    detector = ObjectDetector(model_path=MODEL_PATH, imgsz=IMGSZ, conf=CONF_THRESHOLD)
    visualizer = Visualizer()

    # ── OpenCV 윈도우 사전 생성 (macOS에서 키 입력 수신을 위해 필수) ──
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # ── FPS 계산용 변수 ──
    fps = 0.0
    frame_count = 0
    fps_start_time = time.time()

    print("\n" + "=" * 50)
    print("  파이프라인 실행 중 — 'q' / ESC / Ctrl+C 로 종료")
    print("=" * 50 + "\n")

    try:
        while not _shutdown_flag.is_set():
            # ── 윈도우 닫기(X 버튼) 감지 ──
            if _check_window_closed(WINDOW_NAME):
                print("[Main] 🪟 윈도우 닫힘 감지 → 종료")
                break

            # ── 최신 프레임 가져오기 (비동기 읽기) ──
            grabbed, frame = video_getter.read()

            if not grabbed or frame is None:
                # 아직 프레임을 못 받았거나 연결 대기 중
                if not video_getter.connected:
                    # 연결 대기 화면 표시
                    wait_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        wait_frame, "Waiting for RTSP stream...", (50, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA
                    )
                    cv2.imshow(WINDOW_NAME, wait_frame)

                # ── 키 입력 확인: 'q' 또는 ESC(27) → 종료 ──
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q") or key == 27:
                    break
                continue

            # ── YOLOv8 추론 수행 + 지연 시간 측정 ──
            t_start = time.time()
            result = detector.detect(frame)
            latency_ms = (time.time() - t_start) * 1000.0

            # ── FPS 계산 (1초 단위 갱신) ──
            frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start_time = time.time()

            # ── 시각화 및 화면 출력 ──
            display = visualizer.draw(frame, result, fps, latency_ms)
            cv2.imshow(WINDOW_NAME, display)

            # ── 키 입력 확인: 'q' 또는 ESC(27) → 안전 종료 ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("\n[Main] ⚠️  KeyboardInterrupt 수신")

    finally:
        # ────────────────────────────────────────
        # 클린업: 스레드 종료 + 자원 해제
        # ────────────────────────────────────────
        print("[Main] 🧹 클린업 시작...")
        _shutdown_flag.set()                # 혹시 남아있을 다른 스레드에도 알림
        video_getter.stop()                 # 생산자 스레드 종료 및 VideoCapture 해제
        cv2.destroyAllWindows()             # OpenCV 윈도우 해제
        cv2.waitKey(1)                      # macOS: destroyAllWindows 이벤트 플러시
        print("[Main] ✅ 파이프라인 정상 종료")


if __name__ == "__main__":
    main()
