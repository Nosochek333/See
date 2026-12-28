from __future__ import annotations

import ctypes
import json
import logging
import os
import queue
import time
from datetime import datetime
from pathlib import Path
from typing import Any
import tkinter as tk

import cv2
import numpy as np

from .card_recognizer import warp_card
from .config import VisionConfig, save_zones
from .detector import CardDetection
from .language import LanguagePack
from .worker import CaptureWorker, WorkerResult


_COLOR_KEY = "#ff00ff"
logger = logging.getLogger("card_screen_vision.overlay")


def _make_click_through(window: tk.Tk) -> None:
    """Make the actual top-level HWND click-through without changing its alpha mode.

    Tk owns the layered-window/color-key setup. Forcing WS_EX_LAYERED manually
    on Tk's child HWND can break color-key transparency on some Windows builds.
    """
    if os.name != "nt":
        raise RuntimeError("The transparent desktop overlay is supported on Windows only.")

    try:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_ancestor = user32.GetAncestor
        get_ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
        get_ancestor.restype = wintypes.HWND

        hwnd = get_ancestor(wintypes.HWND(window.winfo_id()), 2)  # GA_ROOT
        if not hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t

        GWL_EXSTYLE = -20
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        style = get_long(hwnd, GWL_EXSTYLE)
        if not set_long(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW):
            error = ctypes.get_last_error()
            if error:
                raise ctypes.WinError(error)

        set_pos = user32.SetWindowPos
        set_pos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, wintypes.UINT]
        set_pos.restype = wintypes.BOOL
        SWP_NOSIZE = 0x0001
        SWP_NOMOVE = 0x0002
        SWP_NOACTIVATE = 0x0010
        SWP_FRAMECHANGED = 0x0020
        HWND_TOPMOST = wintypes.HWND(-1)
        ok = set_pos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                     SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_FRAMECHANGED)
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

        # The overlay is drawn on the same desktop that DXcam captures.
        # Exclude this top-level window from public screen-capture APIs so its
        # labels and boxes are not misread as new card symbols on the next frame.
        try:
            set_affinity = user32.SetWindowDisplayAffinity
            set_affinity.argtypes = [wintypes.HWND, wintypes.DWORD]
            set_affinity.restype = wintypes.BOOL
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            if set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
                logger.info("Оверлей исключён из захвата экрана Windows.")
            else:
                logger.warning(
                    "Windows не смогла исключить оверлей из захвата (код %d); "
                    "если подписи влияют на распознавание, отключи F10.",
                    ctypes.get_last_error(),
                )
        except Exception:
            logger.warning(
                "SetWindowDisplayAffinity недоступна; оверлей может попадать "
                "в снимки экрана.",
                exc_info=True,
            )
    except Exception as exc:
        raise RuntimeError(f"Не удалось безопасно настроить прозрачное окно: {exc}") from exc


class OverlayApp:
    def __init__(
        self,
        language: LanguagePack,
        config: VisionConfig,
        worker: CaptureWorker,
        output_queue: queue.Queue,
        stop_event,
        *,
        advisor_enabled: bool = False,
        templates=None,
    ) -> None:
        self.language = language
        self.config = config
        self.worker = worker
        self.output_queue = output_queue
        self.stop_event = stop_event
        if os.name != "nt":
            raise RuntimeError("Для экранного прозрачного оверлея требуется Windows 10/11.")

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("Распознавание игральных карт")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=_COLOR_KEY)
        try:
            self.root.attributes("-transparentcolor", _COLOR_KEY)
        except tk.TclError as exc:
            self.root.destroy()
            raise RuntimeError(
                "Tkinter в этой сборке не поддерживает прозрачный цвет окна. "
                "Оверлей не будет показан, чтобы не перекрывать рабочий стол."
            ) from exc

        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        self.origin_x = 0
        self.origin_y = 0
        self.root.geometry(f"{self.screen_width}x{self.screen_height}+0+0")
        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_width,
            height=self.screen_height,
            bg=_COLOR_KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.latest: WorkerResult | None = None
        self.show_boxes = config.show_boxes
        self.show_labels = True
        self.paused = False
        self._key_states: dict[int, bool] = {}
        self._last_error = ""
        self._geometry_set = False
        self._zone_editing = False
        self._zone_drag: dict[str, Any] | None = None
        # Bind directly to the canvas: Tk events from a child do not bubble
        # through arbitrary parent widget bindings.
        self.canvas.bind("<ButtonPress-1>", self._zone_mouse_down)
        self.canvas.bind("<B1-Motion>", self._zone_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._zone_mouse_up)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.advisor_panel = None
        if advisor_enabled:
            if templates is None:
                self.root.destroy()
                raise RuntimeError("Для панели Durak AI не переданы шаблоны распознавания.")
            try:
                from .advisor import DurakAdvisorPanel
                self.advisor_panel = DurakAdvisorPanel(self.root, templates)
            except Exception:
                self.root.destroy()
                raise
        self.root.update_idletasks()
        try:
            _make_click_through(self.root)
        except Exception:
            self.root.destroy()
            raise
        self.root.deiconify()
        self.root.after(16, self._poll)

    def _key_pressed(self, virtual_key: int) -> bool:
        if os.name != "nt":
            return False
        try:
            down = bool(ctypes.windll.user32.GetAsyncKeyState(virtual_key) & 0x8000)
        except Exception:
            return False
        was_down = self._key_states.get(virtual_key, False)
        self._key_states[virtual_key] = down
        return down and not was_down

    def _set_click_through(self, enabled: bool) -> None:
        """Toggle desktop hit-testing while the user edits the zone rectangles."""
        try:
            from ctypes import wintypes
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            get_ancestor = user32.GetAncestor
            get_ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
            get_ancestor.restype = wintypes.HWND
            hwnd = get_ancestor(wintypes.HWND(self.root.winfo_id()), 2)
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = ctypes.c_ssize_t
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_long.restype = ctypes.c_ssize_t
            style = get_long(hwnd, -20)
            updated = (style | 0x20) if enabled else (style & ~0x20)
            ctypes.set_last_error(0)
            set_long(hwnd, -20, updated)
            error = ctypes.get_last_error()
            if error:
                raise ctypes.WinError(error)
            user32.SetWindowPos.argtypes = [
                wintypes.HWND, wintypes.HWND,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            if not user32.SetWindowPos(
                hwnd, wintypes.HWND(-1), 0, 0, 0, 0,
                0x0001 | 0x0002 | 0x0010 | 0x0020,
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        except Exception:
            logger.exception("Не удалось изменить режим кликабельности оверлея")
            raise

    def _toggle_zone_editing(self) -> None:
        self._zone_editing = not self._zone_editing
        self._zone_drag = None
        self._set_click_through(not self._zone_editing)
        if self._zone_editing:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            print("Редактирование зон: перетаскивай рамки или их углы. F11 — сохранить и выйти.")
        else:
            zones = self.worker.detector.get_zones()
            save_zones(self.config.zones_path, zones["hand"], zones["table"])
            print(f"Зоны сохранены в {Path(self.config.zones_path).resolve()}")

    def _zone_frame(self):
        if self.latest is None or self.latest.frame is None:
            return None
        return self.latest.frame

    def _zone_rects_px(self):
        frame = self._zone_frame()
        if frame is None:
            return {}
        return self.worker.detector.get_zone_rectangles(frame.shape)

    def _zone_mouse_down(self, event) -> None:
        if not self._zone_editing:
            return
        frame = self._zone_frame()
        if frame is None:
            return
        x, y = float(event.x), float(event.y)
        rects = self._zone_rects_px()
        handle_hits = []
        for name, rect in rects.items():
            x1, y1, x2, y2 = rect
            corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
            for corner_index, (cx, cy) in enumerate(corners):
                distance = (x - cx) ** 2 + (y - cy) ** 2
                if distance <= 20 ** 2:
                    handle_hits.append((distance, name, corner_index))
        if handle_hits:
            _distance, name, corner_index = min(handle_hits)
            mode = "resize"
        else:
            inside = []
            for name, (x1, y1, x2, y2) in rects.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    inside.append(((x - cx) ** 2 + (y - cy) ** 2, name))
            if not inside:
                return
            _distance, name = min(inside)
            corner_index = -1
            mode = "move"
        zones = self.worker.detector.get_zones()
        self._zone_drag = {
            "name": name,
            "mode": mode,
            "corner": corner_index,
            "start": (x, y),
            "initial": tuple(zones[name]),
        }

    def _zone_mouse_move(self, event) -> None:
        drag = self._zone_drag
        frame = self._zone_frame()
        if not self._zone_editing or drag is None or frame is None:
            return
        height, width = frame.shape[:2]
        sx, sy = drag["start"]
        dx = (float(event.x) - sx) / max(1, width)
        dy = (float(event.y) - sy) / max(1, height)
        x1, y1, x2, y2 = drag["initial"]
        if drag["mode"] == "move":
            box_w, box_h = x2 - x1, y2 - y1
            x1 = max(0.0, min(1.0 - box_w, x1 + dx))
            y1 = max(0.0, min(1.0 - box_h, y1 + dy))
            x2, y2 = x1 + box_w, y1 + box_h
        else:
            corner = drag["corner"]
            if corner in (0, 3):
                x1 = max(0.0, min(x2 - 0.05, x1 + dx))
            if corner in (1, 2):
                x2 = min(1.0, max(x1 + 0.05, x2 + dx))
            if corner in (0, 1):
                y1 = max(0.0, min(y2 - 0.05, y1 + dy))
            if corner in (2, 3):
                y2 = min(1.0, max(y1 + 0.05, y2 + dy))
        zones = self.worker.detector.get_zones()
        zones[drag["name"]] = (x1, y1, x2, y2)
        self.worker.detector.set_zones(zones["hand"], zones["table"])

    def _zone_mouse_up(self, _event) -> None:
        if not self._zone_editing or self._zone_drag is None:
            return
        zones = self.worker.detector.get_zones()
        save_zones(self.config.zones_path, zones["hand"], zones["table"])
        self._zone_drag = None

    def _poll(self) -> None:
        try:
            while True:
                self.latest = self.output_queue.get_nowait()
        except queue.Empty:
            pass

        if self._key_pressed(0x77):  # F8 pause/resume
            self.paused = not self.paused
            self.worker.paused = self.paused
            print("Анализ приостановлен." if self.paused else "Анализ возобновлён.")
        if self._key_pressed(0x78):  # F9 save full diagnostics
            try:
                self._save_debug()
            except Exception:
                logger.exception("Не удалось сохранить диагностический пакет F9")
                print("Не удалось сохранить диагностику. Подробности: logs/card_screen_vision.log")
        if self._key_pressed(0x79):  # F10 toggle labels
            self.show_labels = not self.show_labels
        if self._key_pressed(0x7A):  # F11 editable detection zones
            try:
                self._toggle_zone_editing()
            except Exception:
                logger.exception("Не удалось переключить редактор зон")
        if self._key_pressed(0x76) and self.advisor_panel is not None:  # F7 show/hide advisor
            try:
                if self.advisor_panel.window.state() == "withdrawn":
                    self.advisor_panel.show()
                else:
                    self.advisor_panel.hide()
            except tk.TclError:
                pass
        if self._key_pressed(0x7B):  # F12 exit
            self.close()
            return

        if self.advisor_panel is not None and self.latest is not None:
            try:
                self.advisor_panel.update(self.latest)
            except Exception:
                logger.exception("Ошибка обновления панели Durak AI")
        self._draw()
        self.root.after(16, self._poll)

    def _draw(self) -> None:
        self.canvas.delete("all")
        if self.paused or self.latest is None:
            return
        if not self._geometry_set and self.latest.frame is not None:
            frame_h, frame_w = self.latest.frame.shape[:2]
            self.screen_width, self.screen_height = frame_w, frame_h
            self.origin_x, self.origin_y = self.latest.origin_x, self.latest.origin_y
            geometry = f"{frame_w}x{frame_h}{self.origin_x:+d}{self.origin_y:+d}"
            self.root.geometry(geometry)
            self.canvas.configure(width=frame_w, height=frame_h)
            self._geometry_set = True

        if self.latest.error:
            if self.latest.error != self._last_error:
                print(f"Ошибка захвата экрана: {self.latest.error}")
                logger.error("Ошибка захвата экрана: %s", self.latest.error)
                self._last_error = self.latest.error
            return
        self._last_error = ""
        self._draw_zones()
        self._draw_recognition_windows()
        trump = (self.latest.diagnostics or {}).get("trump", {})
        if trump.get("detected") and trump.get("suit"):
            suit_name = self.language.suits.get(trump["suit"], trump["suit"]).upper()
            rank = trump.get("rank")
            if rank:
                trump_name = self.language.card_name(rank, trump["suit"]).upper()
            else:
                trump_name = f"МАСТЬ: {suit_name}"
            symbol_box = trump.get("symbol_bbox") or [8, 8, 28, 28]
            tx1, ty1, tx2, ty2 = [int(value) for value in symbol_box]
            text_id = self.canvas.create_text(
                max(4, tx1),
                max(18, ty1 - 9),
                text=f"КОЗЫРЬ: {trump_name}",
                anchor="sw",
                fill="#ffffff",
                font=("Segoe UI", 10, "bold"),
            )
            label_box = self.canvas.bbox(text_id)
            if label_box:
                self.canvas.create_rectangle(
                    label_box[0] - 4, label_box[1] - 2,
                    label_box[2] + 4, label_box[3] + 2,
                    fill="#14251b", outline="#e6c84f", width=1,
                )
                self.canvas.tag_raise(text_id)

        detections = self.latest.detections
        for detection in detections:
            quad = list(detection.quad)
            if self.show_boxes:
                zone_color = "#27d98a" if detection.zone == "hand" else "#ff5868" if detection.zone == "table" else "#e2d35d"
                for i in range(4):
                    x1, y1 = quad[i]
                    x2, y2 = quad[(i + 1) % 4]
                    self.canvas.create_line(x1, y1, x2, y2, fill=zone_color, width=2)
            if not self.show_labels:
                continue
            label = self.language.card_name(detection.rank, detection.suit)
            x1 = max(2, min(p[0] for p in quad))
            y1 = max(2, min(p[1] for p in quad) - 25)
            text_id = self.canvas.create_text(
                x1 + 6, y1 + 3,
                text=label,
                anchor="nw",
                fill="#ffffff",
                font=("Segoe UI", 11, "bold"),
            )
            bbox = self.canvas.bbox(text_id)
            if bbox:
                self.canvas.create_rectangle(
                    bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2,
                    fill="#14251b", outline="#27e36b", width=1,
                )
                self.canvas.tag_raise(text_id)

    def _draw_recognition_windows(self) -> None:
        """Show the exact small ROIs used for trump and turn-prompt recognition."""
        diagnostics = self.latest.diagnostics or {}
        trump = diagnostics.get("trump", {}) or {}
        game_ui = diagnostics.get("game_ui", {}) or {}

        windows = (
            (
                trump.get("search_region"),
                "#ffd34e",
                "ОКНО КОЗЫРЯ",
                "НАЙДЕН" if trump.get("detected") else "ПОИСК",
            ),
            (
                game_ui.get("prompt_region"),
                "#45d9ff",
                "ОКНО ХОДА",
                game_ui.get("prompt_text") or "ОЖИДАНИЕ",
            ),
        )
        for region, color, title, state in windows:
            if not isinstance(region, (list, tuple)) or len(region) != 4:
                continue
            try:
                x1, y1, x2, y2 = (int(value) for value in region)
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue

            self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=color, width=3, dash=(5, 3),
            )
            label = f"{title}: {state}"
            text_id = self.canvas.create_text(
                x1 + 3, max(2, y1 - 5),
                text=label,
                anchor="sw",
                fill=color,
                font=("Segoe UI", 9, "bold"),
            )
            label_box = self.canvas.bbox(text_id)
            if label_box:
                self.canvas.create_rectangle(
                    label_box[0] - 3, label_box[1] - 2,
                    label_box[2] + 3, label_box[3] + 2,
                    fill="#101820", outline=color, width=1,
                )
                self.canvas.tag_raise(text_id)

    def _draw_zones(self) -> None:
        rects = self._zone_rects_px()
        if not rects:
            return
        styles = {
            "hand": ("#28e28c", "РУКА"),
            "table": ("#ff596b", "СТОЛ"),
        }
        for name, (x1, y1, x2, y2) in rects.items():
            color, label = styles[name]
            width = 4 if self._zone_editing else 2
            dash = () if self._zone_editing else (7, 4)
            self.canvas.create_rectangle(
                x1, y1, x2, y2, outline=color, width=width, dash=dash,
            )
            self.canvas.create_text(
                x1 + 7, y1 + 7, text=label, anchor="nw",
                fill=color, font=("Segoe UI", 11, "bold"),
            )
            if self._zone_editing:
                for cx, cy in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                    self.canvas.create_oval(
                        cx - 7, cy - 7, cx + 7, cy + 7,
                        fill=color, outline="#ffffff", width=1,
                    )
        if self._zone_editing:
            self.canvas.create_text(
                12, 12, anchor="nw",
                text="F11 — выйти из настройки зон | Тяни рамку для перемещения, углы для изменения размера",
                fill="#ffffff", font=("Segoe UI", 11, "bold"),
            )

    def _save_debug(self) -> None:
        if self.latest is None or self.latest.frame is None:
            print("Снимок экрана ещё не получен. Подожди первый кадр и нажми F9 ещё раз.")
            logger.warning("F9 нажата до получения первого снимка экрана")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base_directory = Path(self.config.debug_directory)
        session_directory = base_directory / f"diagnostics_{stamp}"
        session_directory.mkdir(parents=True, exist_ok=True)
        frame = self.latest.frame
        saved: list[str] = []

        def save_image(path: Path, image) -> None:
            if image is None or getattr(image, "size", 0) == 0:
                return
            if cv2.imwrite(str(path), image):
                saved.append(path.name)
            else:
                logger.error("Не удалось записать диагностическое изображение: %s", path)

        save_image(session_directory / "screen.png", frame)

        # Save the exact UI text crop used for turn-state classification.
        game_ui = diagnostics.get("game_ui", {}) or {}
        prompt_region = game_ui.get("prompt_region")
        if isinstance(prompt_region, (list, tuple)) and len(prompt_region) == 4:
            px1, py1, px2, py2 = map(int, prompt_region)
            if px2 > px1 and py2 > py1:
                save_image(
                    session_directory / "game_ui_prompt_roi.png",
                    frame[max(0, py1):min(frame.shape[0], py2),
                          max(0, px1):min(frame.shape[1], px2)],
                )

        # Draw every rectangle that passed geometric filters, not only recognized cards.
        annotated = frame.copy()
        diagnostics = self.latest.diagnostics or {}
        candidates = diagnostics.get("candidates", [])
        for index, candidate in enumerate(candidates, start=1):
            quad = candidate.get("quad")
            if not quad or len(quad) != 4:
                continue
            points = np.array(quad, dtype=__import__("numpy").int32).reshape((-1, 1, 2))
            status = candidate.get("status", "")
            recognition_status = candidate.get("recognition_status", "")
            status_ru = {
                "recognized": "распознано",
                "below_min_confidence": "низкая уверенность",
                "unknown_rank_or_suit": "неизвестный ранг/масть",
                "not_white_card_surface": "не игровая карта",
                "outside_detected_green_table": "за границами стола",
                "warp_failed": "не удалось выровнять",
                "selected_for_recognition": "проверяется",
                "duplicate_overlap": "повторный контур",
                "duplicate_full_card": "уже найдено целиком",
                "replaced_weaker_full_card": "уверенность улучшена по индексу",
                "replaced_mismatched_full_card": "исправлено по индексу",
            }.get(recognition_status or status, recognition_status or status or "кандидат")
            if recognition_status == "recognized":
                color = (0, 255, 0)
            elif recognition_status in {"outside_detected_green_table", "not_white_card_surface"}:
                color = (0, 0, 255)
            elif status == "duplicate_overlap":
                color = (0, 190, 255)
            elif status == "selected_for_recognition":
                color = (255, 220, 0)
            else:
                color = (255, 150, 0)
            cv2.polylines(annotated, [points], True, color, 2, cv2.LINE_AA)
            x1, y1 = candidate.get("bbox", [0, 0, 0, 0])[:2]
            cv2.putText(
                annotated,
                f"{index}:{candidate.get('recognized_rank', '?')}{candidate.get('recognized_suit', '?')} "
                f"{status_ru}",
                (max(0, int(x1)), max(16, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
        for detection in self.latest.detections:
            pts = np.array(detection.quad, dtype=__import__("numpy").int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], True, (255, 0, 255), 3, cv2.LINE_AA)
        save_image(session_directory / "candidates.png", annotated)

        for name, mask in (self.latest.debug_masks or {}).items():
            safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)
            filename = "working_frame.png" if name == "working_frame" else f"mask_{safe_name}.png"
            save_image(session_directory / filename, mask)

        # Save a separate crop for every strongest geometric candidate. This helps
        # distinguish a detector miss from an overly strict recognition threshold.
        for index, candidate in enumerate(candidates[:40], start=1):
            bbox = candidate.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(value) for value in bbox]
            h, w = frame.shape[:2]
            x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
            y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
            quad = candidate.get("quad")
            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
                save_image(session_directory / f"candidate_{index:02d}_{candidate.get('mask', 'mask')}.png", crop)
            if candidate.get("mask") == "fan-index":
                for part_name in ("rank", "suit"):
                    part_box = candidate.get(f"{part_name}_component_bbox")
                    if part_box and len(part_box) == 4:
                        px1, py1, px2, py2 = map(int, part_box)
                        px1, px2 = max(0, min(w, px1)), max(0, min(w, px2))
                        py1, py2 = max(0, min(h, py1)), max(0, min(h, py2))
                        if px2 > px1 and py2 > py1:
                            save_image(session_directory / f"fan_{index:02d}_{part_name}.png", frame[py1:py2, px1:px2])
            elif quad and len(quad) == 4:
                warped = warp_card(frame, np.asarray(quad, dtype=np.float32))
                save_image(session_directory / f"warped_candidate_{index:02d}.png", warped)

        report = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "capture_origin": {"x": self.latest.origin_x, "y": self.latest.origin_y},
            "capture_fps_estimate": round(float(self.latest.capture_fps or self.latest.fps), 3),
            "tracking_fps_estimate": round(
                float((diagnostics.get("pipeline") or {}).get("tracking_fps", self.latest.fps)), 3
            ),
            "recognition_fps_estimate": round(
                float((diagnostics.get("pipeline") or {}).get("full_recognition_fps", self.latest.fps)), 3
            ),
            "processing_ms": round(float(self.latest.processing_ms), 2),
            "frame_sequence": int(self.latest.frame_sequence),
            "detection_count": len(self.latest.detections),
            "detections": [
                {
                    "rank": item.rank,
                    "suit": item.suit,
                    "confidence": round(float(item.confidence), 4),
                    "rank_confidence": round(float(item.rank_confidence), 4),
                    "suit_confidence": round(float(item.suit_confidence), 4),
                    "bbox": list(item.bbox),
                }
                for item in self.latest.detections
            ],
            "diagnostics": diagnostics,
            "saved_images": saved,
        }
        json_path = session_directory / "diagnostics.json"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        mask_lines = []
        for name, stats in diagnostics.get("masks", {}).items():
            mask_lines.append(
                f"{name}: контуров={stats.get('contours_total', 0)}, "
                f"проверено={stats.get('contours_examined', 0)}, "
                f"геометрия_пройдена={stats.get('passed_geometry', 0)}, "
                f"слишком_мало={stats.get('reject_rect_too_small', 0)}, "
                f"неверная_пропорция={stats.get('reject_aspect_ratio', 0)}, "
                f"неверная_заполненность={stats.get('reject_fill_ratio', 0)}"
            )
        report_text = [
            "РАСПОЗНАВАНИЕ ИГРАЛЬНЫХ КАРТ — ОТЧЁТ ДИАГНОСТИКИ",
            f"Размер исходного кадра: {diagnostics.get('frame_shape', 'неизвестно')}",
            f"Размер кадра для анализа: {diagnostics.get('working_shape', 'неизвестно')}",
            f"Масштаб: {diagnostics.get('scale', 'неизвестно')}",
            f"Ширина анализа: {diagnostics.get('processing_width', 'неизвестно')}",
            f"Минимальная / максимальная площадь прямоугольника: {diagnostics.get('min_card_area_working_px', 'неизвестно')} / {diagnostics.get('max_card_area_working_px', 'неизвестно')}",
            f"Геометрических кандидатов: {diagnostics.get('candidates_before_dedup', 0)}",
            f"Кандидатов передано на распознавание: {diagnostics.get('candidates_after_dedup', 0)}",
            f"Тип сцены: {diagnostics.get('scene_profile', 'неизвестно')}",
            f"Границы зелёного игрового стола: {diagnostics.get('green_table_bounds_full_px', 'неизвестно')}",
            f"Отброшено за пределами стола: {diagnostics.get('filtered_outside_table', 0)}",
            f"Отброшено как не-карты: {diagnostics.get('filtered_non_card_surface', 0)}",
            f"Распознано карт: {len(self.latest.detections)}",
            "Результаты распознавания кандидатов:",
            *[
                f"рамка {item.get('bbox')}: "
                f"{ { 'recognized': 'распознано', 'below_min_confidence': 'низкая уверенность', 'unknown_rank_or_suit': 'неизвестный ранг/масть', 'not_white_card_surface': 'не игровая карта', 'outside_detected_green_table': 'за границами стола', 'duplicate_full_card': 'уже найдено целиком', 'replaced_weaker_full_card': 'уверенность улучшена по индексу', 'replaced_mismatched_full_card': 'исправлено по индексу' }.get(item.get('recognition_status', item.get('status', '?')), 'кандидат') } "
                f"{item.get('recognized_rank', '?')}{item.get('recognized_suit', '?')} "
                f"уверенность={item.get('confidence', 'нет данных')}; белая_поверхность={item.get('white_surface_ratio', 'нет данных')}"
                for item in candidates if item.get('status') == 'selected_for_recognition'
            ],
            "",
            "Статистика контуров по маскам:",
            *(mask_lines or ["Статистика масок отсутствует."]),
            "",
            "Поиск перекрытых карт в руке:",
            f"Компонентов: {diagnostics.get('fan_index', {}).get('components', 0)}; "
            f"пар: {diagnostics.get('fan_index', {}).get('pair_candidates', 0)}; "
            f"добавлено карт: {diagnostics.get('fan_index', {}).get('accepted', 0)}; "
            f"заменено слабых распознаваний: {diagnostics.get('fan_index', {}).get('replaced_weaker_or_mismatched', 0)}; "
            f"повторов пропущено: {diagnostics.get('fan_index', {}).get('duplicates_suppressed', 0)}.",
            "",
            "Подсказка: если контуров нет, смотри screen.png и mask_*.png; "
            "если кандидаты есть, но карт нет — смотри candidate_*.png и diagnostics.json.",
        ]
        (session_directory / "report.txt").write_text("\n".join(report_text), encoding="utf-8")

        logger.info(
            "Диагностический пакет F9 сохранён: %s (кандидатов=%s, отобрано=%s, распознано=%s)",
            session_directory,
            diagnostics.get("candidates_before_dedup", 0),
            diagnostics.get("candidates_after_dedup", 0),
            len(self.latest.detections),
        )
        print(f"Диагностический пакет F9 сохранён: {session_directory.resolve()}")
        print("Пришли всю папку diagnostics_..., особенно diagnostics.json, screen.png и mask_*.png.")

    def close(self) -> None:
        if not self.stop_event.is_set():
            self.stop_event.set()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        print("Отслеживание экрана запущено.")
        if self.advisor_panel is not None:
            print("F7 — панель Durak AI | F8 — пауза/продолжить | F9 — диагностика | F10 — подписи | F11 — зоны | F12 — выход")
        else:
            print("F8 — пауза/продолжить | F9 — диагностика | F10 — подписи | F11 — зоны | F12 — выход")
        try:
            self.root.mainloop()
        finally:
            self.stop_event.set()
            try:
                if self.root.winfo_exists():
                    self.root.destroy()
            except tk.TclError:
                pass
            if self.worker.is_alive():
                self.worker.join(timeout=2.0)
        print("Отслеживание экрана остановлено.")
