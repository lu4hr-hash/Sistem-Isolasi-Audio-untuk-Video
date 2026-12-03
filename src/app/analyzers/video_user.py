"""Kriteria 1f: Analisis pengguna dalam video dan apa yang pengguna lakukan (multimodal)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.analyzers.video_technical import SampledVideoData, sample_video_frames
from app.schemas import UserActivitySegment, UserVisualBehaviorReport


class _VisualDetectorSuite:
    """Wrapper detektor wajah, pose, dan tangan (MediaPipe + OpenCV fallback)."""

    def __init__(self) -> None:
        self.mp_face = None
        self.mp_pose = None
        self.mp_hands = None
        self.haar_face = None
        self.haar_profile = None

        try:
            import mediapipe as mp

            if hasattr(mp, "solutions"):
                self.mp_face = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.45
                )
                self.mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,
                    min_detection_confidence=0.45,
                )
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.45,
                )
        except Exception:
            pass

        try:
            cascade_dir = getattr(cv2, "data", None)
            if cascade_dir is not None:
                front_path = Path(cascade_dir.haarcascades) / "haarcascade_frontalface_default.xml"
                prof_path = Path(cascade_dir.haarcascades) / "haarcascade_profileface.xml"
                if front_path.exists():
                    self.haar_face = cv2.CascadeClassifier(str(front_path))
                if prof_path.exists():
                    self.haar_profile = cv2.CascadeClassifier(str(prof_path))
        except Exception:
            pass

    def detect_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces: list[tuple[float, float, float, float]] = []  # (cx, cy, bw, bh) ternormalisasi
        pose_points: list[tuple[float, float]] = []
        hand_points: list[tuple[float, float]] = []

        if self.mp_face is not None:
            try:
                res = self.mp_face.process(rgb)
                if res and res.detections:
                    for det in res.detections:
                        box = det.location_data.relative_bounding_box
                        bw = max(0.0, float(box.width))
                        bh = max(0.0, float(box.height))
                        cx = float(box.xmin) + bw * 0.5
                        cy = float(box.ymin) + bh * 0.5
                        faces.append((cx, cy, bw, bh))
            except Exception:
                pass

        if not faces and self.haar_face is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            rects = self.haar_face.detectMultiScale(
                gray, scaleFactor=1.12, minNeighbors=4, minSize=(28, 28)
            )
            if len(rects) == 0 and self.haar_profile is not None:
                rects = self.haar_profile.detectMultiScale(
                    gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28)
                )
            for (x, y, bw_px, bh_px) in rects:
                faces.append(
                    (
                        (x + bw_px * 0.5) / max(w, 1),
                        (y + bh_px * 0.5) / max(h, 1),
                        bw_px / max(w, 1),
                        bh_px / max(h, 1),
                    )
                )

        if self.mp_pose is not None:
            try:
                p_res = self.mp_pose.process(rgb)
                if p_res and p_res.pose_landmarks:
                    for idx in (0, 11, 12, 15, 16):
                        lm = p_res.pose_landmarks.landmark[idx]
                        if lm.visibility > 0.35:
                            pose_points.append((float(lm.x), float(lm.y)))
            except Exception:
                pass

        if self.mp_hands is not None:
            try:
                h_res = self.mp_hands.process(rgb)
                if h_res and h_res.multi_hand_landmarks:
                    for hand_lms in h_res.multi_hand_landmarks:
                        lm0 = hand_lms.landmark[0]
                        hand_points.append((float(lm0.x), float(lm0.y)))
            except Exception:
                pass

        return {
            "faces": faces,
            "pose_points": pose_points,
            "hand_points": hand_points,
        }

    def close(self) -> None:
        for comp in (self.mp_face, self.mp_pose, self.mp_hands):
            if comp is not None and hasattr(comp, "close"):
                try:
                    comp.close()
                except Exception:
                    pass


def _describe_region(cx: float, cy: float) -> str:
    horiz = "Kiri" if cx < 0.35 else ("Kanan" if cx > 0.65 else "Tengah")
    vert = "Atas" if cy < 0.35 else ("Bawah" if cy > 0.65 else "Tengah")
    if horiz == "Tengah" and vert == "Tengah":
        return "Tengah Layar"
    if horiz == "Tengah":
        return f"Tengah {vert}"
    if vert == "Tengah":
        return f"Sisi {horiz}"
    return f"{horiz} {vert}"


def _classify_motion_level(val: float, low_th: float, high_th: float) -> str:
    if val >= high_th:
        return "Tinggi / Aktif"
    if val >= low_th:
        return "Sedang"
    return "Minimal / Tenang"


def analyze_user_visual_behavior(
    source: Path | SampledVideoData,
    user_speech_segments: list[list[float]] | None = None,
    audio_category_shares: dict[str, float] | None = None,
    motion_timeline: list[dict[str, float]] | None = None,
) -> UserVisualBehaviorReport:
    """Menganalisis keberadaan visual pengguna, gerakan kepala/tangan, konteks layar, dan aktivitas."""
    sampled = (
        source if isinstance(source, SampledVideoData) else sample_video_frames(source)
    )
    frames = sampled.frames_bgr
    times = sampled.timestamps
    duration = sampled.metadata.duration_seconds

    suite = _VisualDetectorSuite()
    face_frames = 0
    max_faces = 0
    face_centers: list[tuple[float, float]] = []
    face_areas: list[float] = []
    pose_centers: list[tuple[float, float]] = []
    hand_frames = 0
    hand_shifts: list[float] = []
    edge_densities: list[float] = []
    frame_motion_vals: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_hand: tuple[float, float] | None = None

    try:
        for frame in frames:
            det = suite.detect_frame(frame)
            faces = det["faces"]
            if faces:
                face_frames += 1
                max_faces = max(max_faces, len(faces))
                # Ambil wajah terbesar sebagai wajah pengguna utama
                main_face = max(faces, key=lambda b: b[2] * b[3])
                face_centers.append((main_face[0], main_face[1]))
                face_areas.append(main_face[2] * main_face[3])

            if det["pose_points"]:
                pts = np.array(det["pose_points"], dtype=np.float32)
                pose_centers.append((float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))))

            if det["hand_points"]:
                hand_frames += 1
                hp = det["hand_points"][0]
                if prev_hand is not None:
                    hand_shifts.append(float(np.hypot(hp[0] - prev_hand[0], hp[1] - prev_hand[1])))
                prev_hand = hp

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 180)
            edge_densities.append(float(np.mean(edges > 0)))
            if prev_gray is not None:
                frame_motion_vals.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray
    finally:
        suite.close()

    total_sampled = max(1, len(frames))
    presence_ratio = round(face_frames / total_sampled, 4)
    user_visible = presence_ratio >= 0.08 or len(pose_centers) >= max(2, total_sampled // 10)

    mean_edge = float(np.mean(edge_densities)) if edge_densities else 0.0
    mean_frame_diff = float(np.mean(frame_motion_vals)) if frame_motion_vals else 0.0

    # Analisis layout kamera / webcam
    webcam_region: str | None = None
    if not user_visible:
        layout_mode = "Rekaman Layar / Tanpa Kamera Pengguna"
    elif max_faces >= 2:
        layout_mode = "Multi-Orang / Kolaborasi"
    else:
        med_area = float(np.median(face_areas)) if face_areas else 0.0
        med_cx = float(np.median([c[0] for c in face_centers])) if face_centers else 0.5
        med_cy = float(np.median([c[1] for c in face_centers])) if face_centers else 0.5
        is_corner_or_edge = med_cx < 0.33 or med_cx > 0.67 or med_cy < 0.30 or med_cy > 0.68
        if med_area < 0.14 and is_corner_or_edge:
            layout_mode = "Webcam Overlay (Gaming / Streaming)"
            webcam_region = _describe_region(med_cx, med_cy)
        elif med_area < 0.05:
            layout_mode = "Kamera Jauh / Aktivitas Ruangan"
            webcam_region = _describe_region(med_cx, med_cy)
        else:
            layout_mode = "Kamera Penuh (Talking Head / Vlog)"
            webcam_region = _describe_region(med_cx, med_cy)

    # Analisis gerakan kepala & tangan
    if len(face_centers) >= 2:
        diffs = np.linalg.norm(np.diff(np.array(face_centers), axis=0), axis=1)
        head_motion_val = float(np.mean(diffs))
    elif len(pose_centers) >= 2:
        diffs = np.linalg.norm(np.diff(np.array(pose_centers), axis=0), axis=1)
        head_motion_val = float(np.mean(diffs))
    else:
        head_motion_val = 0.0

    head_motion_level = (
        _classify_motion_level(head_motion_val, 0.012, 0.035)
        if user_visible
        else "Tidak Terlihat di Kamera"
    )

    hand_ratio = hand_frames / total_sampled
    hand_shift_mean = float(np.mean(hand_shifts)) if hand_shifts else 0.0
    if hand_ratio > 0.15 and hand_shift_mean > 0.03:
        hand_gesture = "Aktif Menggerakkan Tangan / Gestur"
    elif hand_ratio > 0.05:
        hand_gesture = "Sesekali Terlihat Gestur Tangan"
    elif user_visible and layout_mode.startswith("Webcam Overlay"):
        hand_gesture = "Tangan Fokus pada Kontrol/Keyboard/Mouse"
    else:
        hand_gesture = "Minim Gestur Tangan Terdeteksi"

    if not user_visible:
        gaze_focus = "Tidak ada wajah terlihat pada frame video"
    elif layout_mode.startswith("Webcam Overlay"):
        gaze_focus = "Mengamati layar utama / gameplay sambil sesekali menoleh ke kamera"
    elif head_motion_val < 0.015:
        gaze_focus = "Menghadap stabil ke arah kamera / mikrofon"
    else:
        gaze_focus = "Dinamis mengikuti objek atau audiens"

    # Klasifikasi konteks layar & aktivitas utama (multimodal visual + audio)
    shares = audio_category_shares or {}
    game_share = float(shares.get("suara_game", 0.0))
    music_share = float(shares.get("suara_musik", 0.0))
    user_voice_share = float(shares.get("suara_pengguna", 0.0))

    if game_share >= 15.0 or (mean_frame_diff > 10.0 and mean_edge > 0.075 and not layout_mode.startswith("Kamera Penuh")):
        screen_type = "Gameplay / Aplikasi Interaktif Berdinamika Tinggi"
    elif layout_mode.startswith("Kamera Penuh"):
        screen_type = "Rekaman Kamera Langsung / Studio"
    elif mean_edge > 0.06 and mean_frame_diff <= 8.0:
        screen_type = "Presentasi / Tutorial / Layar Kerja"
    else:
        screen_type = "Konten Multimedia Campuran"

    if game_share >= 15.0 and user_voice_share >= 12.0:
        primary_activity = "Bermain Game sambil Berkomentar / Live Streaming"
    elif game_share >= 15.0:
        primary_activity = "Bermain Game / Merekam Gameplay"
    elif music_share >= 35.0 and user_voice_share >= 15.0:
        primary_activity = "Berbicara / Bernyanyi dengan Latar Musik"
    elif layout_mode.startswith("Kamera Penuh") and user_voice_share >= 15.0:
        primary_activity = "Monolog Kamera / Vlog / Penjelasan Topik"
    elif user_voice_share >= 15.0:
        primary_activity = "Menjelaskan / Mempresentasikan Materi pada Layar"
    else:
        primary_activity = "Menjalankan Aktivitas Visual / Pemutaran Media"

    # Susun timeline aktivitas berbasis segmen suara pengguna + dinamika visual
    timeline: list[UserActivitySegment] = []
    speech_segs = user_speech_segments or []
    motion_pts = motion_timeline or []

    def _avg_motion(t0: float, t1: float) -> float:
        vals = [p["motion"] for p in motion_pts if t0 <= p["t"] <= t1]
        return float(np.mean(vals)) if vals else mean_frame_diff * 3.0

    if speech_segs:
        cursor = 0.0
        merged: list[tuple[float, float, bool]] = []
        for s_start, s_end in speech_segs:
            if s_start - cursor >= 1.5:
                merged.append((cursor, s_start, False))
            merged.append((s_start, s_end, True))
            cursor = max(cursor, s_end)
        if duration - cursor >= 1.5:
            merged.append((cursor, duration, False))

        # Gabungkan blok kecil agar mudah dibaca (maks ~8 blok utama)
        for seg_s, seg_e, is_speaking in merged[:10]:
            m_val = _avg_motion(seg_s, seg_e)
            if is_speaking:
                act = "Berbicara & Beraksi" if m_val > 20.0 else "Berbicara / Menjelaskan"
                det_txt = (
                    "Pengguna aktif berbicara di tengah aksi visual tinggi."
                    if m_val > 20.0
                    else "Pengguna menyampaikan penjelasan atau komentar."
                )
            else:
                act = "Fokus Aksi / Gameplay" if m_val > 18.0 else "Jeda / Mengamati Layar"
                det_txt = (
                    "Pengguna diam namun aktivitas visual di layar bergerak intens."
                    if m_val > 18.0
                    else "Pengguna berada dalam jeda bicara dengan pergerakan layar tenang."
                )
            timeline.append(
                UserActivitySegment(
                    start=round(seg_s, 2),
                    end=round(seg_e, 2),
                    activity=act,
                    details=det_txt,
                )
            )
    else:
        step = max(2.0, duration / 4.0) if duration > 0 else 1.0
        t = 0.0
        while t < duration:
            t_end = min(duration, t + step)
            m_val = _avg_motion(t, t_end)
            timeline.append(
                UserActivitySegment(
                    start=round(t, 2),
                    end=round(t_end, 2),
                    activity="Aktivitas Visual Tinggi" if m_val > 18.0 else "Aktivitas Visual Stabil",
                    details=f"Intensitas gerakan layar rata-rata {m_val:.1f}%.",
                )
            )
            t = t_end

    vis_desc = (
        f"Pengguna terdeteksi secara visual pada {presence_ratio * 100:.0f}% frame "
        f"({layout_mode}{f' di area {webcam_region}' if webcam_region else ''})"
        if user_visible
        else "Wajah pengguna tidak terlihat langsung pada frame (mode rekaman layar/non-kamera)"
    )
    narrative = (
        f"{vis_desc}. Konteks layar mengarah ke {screen_type.lower()}. "
        f"Aktivitas utama pengguna: {primary_activity}. "
        f"Pergerakan kepala tergolong {head_motion_level.lower()} dengan kondisi gestur: {hand_gesture.lower()}."
    )

    return UserVisualBehaviorReport(
        user_visible_in_video=user_visible,
        user_presence_ratio=presence_ratio,
        max_faces_detected=max_faces,
        camera_layout_mode=layout_mode,
        webcam_region=webcam_region,
        screen_content_type=screen_type,
        head_motion_level=head_motion_level,
        hand_gesture_activity=hand_gesture,
        gaze_focus=gaze_focus,
        primary_user_activity=primary_activity,
        activity_timeline=timeline,
        narrative_summary=narrative,
    )
