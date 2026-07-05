            col = tuple(int(c * flick_flash) for c in neon)
            cv2.putText(frame, "AIR RIGHT-CLICK", (w // 2 - 132, h - 72), self.FONT, 0.62, col, 2, cv2.LINE_AA)

        hint = "Q QUIT  //  POINT MOVE  //  PINCH LEFT  //  PEACE RIGHT  //  FIST DRAG  //  SPIDERMAN MODE"
        cv2.putText(frame, hint, (18, h - 20), self.FONT, 0.42, neon, 1, cv2.LINE_AA)
        return frame

    def _draw_grid(self, frame) -> None:
        h, w = frame.shape[:2]
        grid = frame.copy()
        for x in range(0, w, CFG.ui_grid_px):
            cv2.line(grid, (x, 92), (x, h - 56), CFG.neon, 1, cv2.LINE_AA)
        for y in range(92, h - 56, CFG.ui_grid_px):
            cv2.line(grid, (0, y), (w, y), CFG.neon, 1, cv2.LINE_AA)
        cv2.addWeighted(grid, 0.07, frame, 0.93, 0, frame)

    def _draw_corner_brackets(self, frame, w: int, h: int) -> None:
        neon = CFG.neon
        size = 42
        pad = 10
        corners = [
            ((pad, pad), (pad + size, pad), (pad, pad + size)),
            ((w - pad, pad), (w - pad - size, pad), (w - pad, pad + size)),
            ((pad, h - pad), (pad + size, h - pad), (pad, h - pad - size)),
            ((w - pad, h - pad), (w - pad - size, h - pad), (w - pad, h - pad - size)),
        ]
        for p0, p1, p2 in corners:
            cv2.line(frame, p0, p1, neon, 2, cv2.LINE_AA)
            cv2.line(frame, p0, p2, neon, 2, cv2.LINE_AA)

    def _draw_mode_box(self, frame, mode: Mode) -> None:
        h, w = frame.shape[:2]
        text = f"MODE: {mode.name}"
        font_scale = 0.52
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, self.FONT, font_scale, thickness)
        pad_x, pad_y = 16, 9
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2
        x1 = (w - box_w) // 2
        y1 = 104
        x2 = x1 + box_w
        y2 = y1 + box_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), CFG.black, -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), CFG.neon, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cv2.putText(
            frame,
            text,
            (x1 + pad_x, y1 + pad_y + th),
            self.FONT,
            font_scale,
            CFG.neon,
            thickness,
            cv2.LINE_AA,
        )


class GestureOS:
    def __init__(self) -> None:
        log.info("Initialising GestureOS v4.1 Neon")
        self._mp_hands = mp.solutions.hands
        self._draw = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=CFG.max_num_hands,
            min_detection_confidence=CFG.mp_detect_conf,
            min_tracking_confidence=CFG.mp_track_conf,
            model_complexity=1,
        )

        self.recogniser = GestureRecogniser()
        self.smoother = MouseSmoother()
        self.executor = ActionExecutor()
        self.swiper = SwipeDetector()
        self.flicker = FlickDetector()
        self.stabilizer = GestureStabilizer(CFG.gesture_vote_window, CFG.gesture_min_votes)
        self.action_hold = HoldTimer(CFG.hold_time)
        self.mode_hold = HoldTimer(CFG.mode_hold_time)
        self.hud = HUD()
        self.disc = NeonDisc()
        self.action_maps = build_action_maps(self.executor)

        self.mode = Mode.MOUSE
        self.mode_overlay = ModeOverlay()
        self.mode_overlay.set_mode(self.mode)
        self._last_action = ""
        self._last_action_ts = 0.0
        self._last_mode_sw = 0.0
        self._exit_start = 0.0
        self._flick_flash = 0.0
        self._prev_frame_ts = time.time()
        self._fps = 0.0

    def run(self) -> None:
        cap = cv2.VideoCapture(CFG.cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.cam_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, CFG.cam_buffer_size)

        if not cap.isOpened():
            log.error("Cannot open camera index %s. Change Config.cam_index.", CFG.cam_index)
            self.mode_overlay.close()
            return

        log.info("Camera open. Press Q to quit.")
        VOICE.speak(f"Gesture OS ready. Mode {self.mode.name}")

        empty_frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    empty_frames += 1
                    if empty_frames >= CFG.max_empty_frames:
                        log.warning("Camera returned %s empty frames; still retrying.", empty_frames)
                        empty_frames = 0
                    time.sleep(0.03)
                    continue
                empty_frames = 0

                try:
                    frame = self._process_frame(frame)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    log.warning("Frame processing recovered after error: %s", exc)
                    self._reset_tracking_state()
                    continue

                cv2.imshow("GestureOS v4.1 Neon - press Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    log.info("Q pressed. Quitting.")
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.executor.stop_drag()
            self.mode_overlay.close()
            self._hands.close()
            VOICE.speak("Gesture OS terminated.")
            time.sleep(0.7)
            log.info("GestureOS terminated cleanly.")

    def _process_frame(self, frame):
        now = time.time()
        dt = max(now - self._prev_frame_ts, 1e-6)
        self._prev_frame_ts = now
        self._fps = self._fps * 0.88 + (1.0 / dt) * 0.12

        if CFG.flip_horizontal:
            frame = cv2.flip(frame, 1)

        fh, fw = frame.shape[:2]
        input_frame = frame
        if CFG.process_scale != 1.0:
            input_frame = cv2.resize(
                frame,
                None,
                fx=CFG.process_scale,
                fy=CFG.process_scale,
                interpolation=cv2.INTER_AREA,
            )

        rgb = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        try:
            result = self._hands.process(rgb)
        except Exception as exc:
            log.warning("MediaPipe processing failed this frame: %s", exc)
            result = None
        gesture = Gesture.NONE

        if result and result.multi_hand_landmarks:
            hl = result.multi_hand_landmarks[0]
            lm = hl.landmark
            hand_label = "Right"
            if result.multi_handedness:
                hand_label = result.multi_handedness[0].classification[0].label

            if CFG.draw_landmarks:
                self._draw.draw_landmarks(
                    frame,
                    hl,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._styles.get_default_hand_landmarks_style(),
                    self._styles.get_default_hand_connections_style(),
                )

            raw_gesture = self.recogniser.recognise(hl, hand_label)
            gesture = self.stabilizer.update(raw_gesture)
            pcx, pcy = palm_centre(lm, fw, fh)

            self._handle_mouse_continuous(gesture, lm)
            self._handle_mode_switch(gesture)
            self._handle_safe_exit(gesture)
            self._handle_mouse_flick(gesture, lm)
            self._handle_swipe(lm)
            self._handle_action_hold(gesture)

            hold_progress = max(self.action_hold.progress, self.mode_hold.progress)
            self.disc.draw(frame, pcx, pcy, hold_progress, self.executor.dragging)
        else:
            self._reset_tracking_state()

        self._fade_flick()
        age = time.time() - self._last_action_ts
        return self.hud.draw(
            frame,
            self.mode,
            gesture,
            self._last_action,
            age,
            self._flick_flash,
            self._fps,
        )

    def _handle_mouse_continuous(self, gesture: Gesture, lm) -> None:
        if self.mode != Mode.MOUSE:
            self.executor.stop_drag()
            self.smoother.reset()
            return

        # Keep tracking the index tip while pointing or dragging. This fixes
        # drag-and-drop: a fist now holds the mouse button AND moves the cursor.
        if gesture in {Gesture.POINTING, Gesture.FIST}:
            sx, sy = self.smoother.smooth(lm[8].x, lm[8].y)
            self.executor.move_cursor(sx, sy)

        if gesture == Gesture.FIST:
            label = self.executor.start_drag()
            self._record(label)
        elif gesture == Gesture.THUMBS_UP:
            label = self.executor.stop_drag()
            self._record(label)
            self._record(self.executor.scroll_up())
        elif gesture == Gesture.THUMBS_DOWN:
            label = self.executor.stop_drag()
            self._record(label)
            self._record(self.executor.scroll_down())
        else:
            label = self.executor.stop_drag()
            self._record(label)

    def _handle_mouse_flick(self, gesture: Gesture, lm) -> None:
        if self.mode != Mode.MOUSE or gesture not in {Gesture.POINTING, Gesture.PEACE, Gesture.GUN}: