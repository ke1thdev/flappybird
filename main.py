import random
import sys
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import pygame

PY_VER = sys.version_info

try:
    import mediapipe as mp

    if hasattr(mp, "solutions"):
        mp_pose = getattr(mp.solutions, "pose", None)
        mp_hands = getattr(mp.solutions, "hands", None)
        POSE_AVAILABLE = mp_pose is not None
        HANDS_AVAILABLE = mp_hands is not None
        MP_AVAILABLE = POSE_AVAILABLE or HANDS_AVAILABLE
        MP_ERROR = ""
    else:
        mp_pose = None
        mp_hands = None
        POSE_AVAILABLE = False
        HANDS_AVAILABLE = False
        MP_AVAILABLE = False
        MP_ERROR = "Installed mediapipe package does not expose mp.solutions."
except Exception as exc:
    mp_pose = None
    mp_hands = None
    POSE_AVAILABLE = False
    HANDS_AVAILABLE = False
    MP_AVAILABLE = False
    if PY_VER < (3, 9):
        MP_ERROR = (
            f"MediaPipe import failed on Python {PY_VER.major}.{PY_VER.minor}.{PY_VER.micro}: {exc}. "
            "Use Python 3.10/3.11 for reliable camera tracking."
        )
    else:
        MP_ERROR = f"MediaPipe import failed: {exc}"

# --- Game tuning ---
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720
WINDOW_SIZE = (WINDOW_WIDTH, WINDOW_HEIGHT)
FPS = 60
CAMERA_TRACK_WIDTH = 640
CAMERA_TRACK_HEIGHT = 480

START_X_RATIO = 0.24
READY_COUNTDOWN_SECONDS = 3.0

# Physics in world-like units, mapped to pixels.
PIXELS_PER_METER = 130.0
EARTH_GRAVITY_MPS2 = 9.81
BASE_GRAVITY = EARTH_GRAVITY_MPS2 * PIXELS_PER_METER * 0.72  # px/s^2
BASE_FLAP_IMPULSE = -3.35 * PIXELS_PER_METER  # px/s (upward)
MAX_FALL_SPEED = 5.6 * PIXELS_PER_METER  # px/s

BASE_PIPE_SPEED = 300.0  # px/s
BASE_PIPE_SPAWN_FRAMES = 92
BASE_PIPE_GAP = 250
PIPE_MIN_MARGIN = 80
FIRST_PIPE_DELAY_FRAMES = 140
MIN_PIPE_GAP = 210
PIPE_SPACING_MIN = 350.0
MAX_GAP_STEP = 120

POSE_VISIBILITY_MIN = 0.48
ARM_SMOOTH_ALPHA = 0.35
ARM_FLAP_THRESHOLD = 0.026
ARM_FLAP_COOLDOWN = 0.22
ARMS_UP_MARGIN = 0.05

REPLAY_HOLD_FRAMES = 15
HIGH_SCORE_FILE = Path("high_score.txt")
HANDS_UPDATE_INTERVAL_SEC = 1.0 / 24.0
POSE_HOLD_SECONDS = 0.22
POSE_MODEL_COMPLEXITY = 1
HANDS_MODEL_COMPLEXITY = 1
POSE_MIN_DETECT_CONF = 0.55
POSE_MIN_TRACK_CONF = 0.55
HANDS_MIN_DETECT_CONF = 0.50
HANDS_MIN_TRACK_CONF = 0.50

pygame.init()
pygame.display.set_caption("Flappy Bird Arm Flight")
clock = pygame.time.Clock()


def shutdown():
    VID_CAP.release()
    cv.destroyAllWindows()
    pygame.quit()
    sys.exit()


def to_mirrored_screen(x_norm, y_norm):
    return int((1.0 - x_norm) * WINDOW_WIDTH), int(y_norm * WINDOW_HEIGHT)


def draw_arm_polyline(surface, points, color):
    if len(points) == 3 and all(p is not None for p in points):
        pygame.draw.lines(surface, color, False, points, 5)
        pygame.draw.circle(surface, (255, 255, 255), points[-1], 6)


def load_high_score():
    try:
        if not HIGH_SCORE_FILE.exists():
            HIGH_SCORE_FILE.write_text("0", encoding="utf-8")
            return 0
        raw_value = HIGH_SCORE_FILE.read_text(encoding="utf-8").strip()
        if not raw_value:
            return 0
        return max(0, int(raw_value))
    except Exception:
        return 0


def save_high_score(value):
    try:
        HIGH_SCORE_FILE.write_text(str(max(0, int(value))), encoding="utf-8")
    except Exception:
        pass


def build_hand_line_segments(hand_landmarks):
    # Draw only hand lines: wrist to each finger chain.
    chains = [
        [0, 1, 2, 3, 4],
        [0, 5, 6, 7, 8],
        [0, 9, 10, 11, 12],
        [0, 13, 14, 15, 16],
        [0, 17, 18, 19, 20],
    ]
    segments = []
    for chain in chains:
        pts = []
        for idx in chain:
            lm = hand_landmarks.landmark[idx]
            pts.append(to_mirrored_screen(lm.x, lm.y))
        segments.append(pts)
    return segments


def make_pipe_pair():
    global last_gap_position

    top = pipe_starting_template.copy()
    bottom = pipe_starting_template.copy()

    min_gap_position = PIPE_MIN_MARGIN
    max_gap_position = WINDOW_HEIGHT - pipe_gap_size - PIPE_MIN_MARGIN
    if max_gap_position >= min_gap_position:
        if last_gap_position is None:
            gap_position = random.randint(min_gap_position, max_gap_position)
        else:
            local_min = max(min_gap_position, int(last_gap_position - MAX_GAP_STEP))
            local_max = min(max_gap_position, int(last_gap_position + MAX_GAP_STEP))
            if local_max < local_min:
                local_min, local_max = min_gap_position, max_gap_position
            gap_position = random.randint(local_min, local_max)
    else:
        gap_position = min_gap_position

    top.x = WINDOW_WIDTH
    top.y = gap_position - pipe_img.get_height()
    bottom.x = WINDOW_WIDTH
    bottom.y = gap_position + pipe_gap_size
    last_gap_position = gap_position
    return [top, bottom]


# Camera
VID_CAP = cv.VideoCapture(0)
VID_CAP.set(cv.CAP_PROP_BUFFERSIZE, 1)
VID_CAP.set(cv.CAP_PROP_FPS, FPS)
VID_CAP.set(cv.CAP_PROP_FRAME_WIDTH, CAMERA_TRACK_WIDTH)
VID_CAP.set(cv.CAP_PROP_FRAME_HEIGHT, CAMERA_TRACK_HEIGHT)
camera_ok = VID_CAP.isOpened()
if not camera_ok:
    print("Warning: webcam not available. Running keyboard fallback (SPACE).")
if not MP_AVAILABLE:
    print("Warning:", MP_ERROR)
elif not POSE_AVAILABLE:
    print("Warning: Pose tracking is unavailable; arm flight control disabled.")
elif not HANDS_AVAILABLE:
    print("Warning: Hands tracking is unavailable; hand replay disabled.")

screen = pygame.display.set_mode(WINDOW_SIZE)

# Sprites
bg_img = pygame.image.load("sprites/bg.png").convert()
bg_img = pygame.transform.smoothscale(bg_img, WINDOW_SIZE)

bird_img = pygame.image.load("sprites/bird_sprite.png").convert_alpha()
bird_img = pygame.transform.scale(bird_img, (bird_img.get_width() // 6, bird_img.get_height() // 6))
bird_frame = bird_img.get_rect()

pipe_img = pygame.image.load("sprites/pipe_sprite_single.png").convert_alpha()
pipe_img_flipped = pygame.transform.flip(pipe_img, 0, 1)
pipe_starting_template = pipe_img.get_rect()
pipe_frames = deque()

# Fonts (cache once, render text each frame)
font_title = pygame.font.SysFont("Helvetica", 64, bold=True)
font_subtitle = pygame.font.SysFont("Helvetica", 32, bold=True)
font_stage = pygame.font.SysFont("Helvetica", 44, bold=True)
font_hud = pygame.font.SysFont("Helvetica", 28, bold=True)
font_grace = pygame.font.SysFont("Helvetica", 26, bold=True)

# Game state
game_clock = time.perf_counter()
round_start_t = time.perf_counter()
stage = 1
pipe_spawn_timer = 0
pipe_spawn_frames = BASE_PIPE_SPAWN_FRAMES
pipe_spawn_interval_sec = BASE_PIPE_SPAWN_FRAMES / FPS
pipe_speed = BASE_PIPE_SPEED
pipe_gap_size = BASE_PIPE_GAP
score = 0
high_score = load_high_score()
did_update_score = False
game_is_running = False

# Physics
gravity = BASE_GRAVITY
flap_impulse = BASE_FLAP_IMPULSE
bird_y = 0.0
bird_velocity = 0.0

# Arm control
smoothed_arm_y = None
last_smoothed_arm_y = None
last_flap_t = 0.0
arm_quality_ok = False
cached_left_arm_points = []
cached_right_arm_points = []
cached_hand_line_segments = []
last_pose_seen_t = -1.0
last_hands_process_t = 0.0
last_gap_position = None

# Replay by hand
replay_counter = 0


def reset_game():
    global bird_y, bird_velocity, score, did_update_score, pipe_spawn_timer
    global game_clock, round_start_t, stage, game_is_running, pipe_spawn_frames, pipe_spawn_interval_sec
    global pipe_speed, pipe_gap_size, smoothed_arm_y, last_smoothed_arm_y
    global replay_counter, arm_quality_ok, cached_left_arm_points, cached_right_arm_points
    global cached_hand_line_segments, last_pose_seen_t, last_hands_process_t, last_gap_position

    bird_frame.center = (int(WINDOW_WIDTH * START_X_RATIO), WINDOW_HEIGHT // 2)
    bird_y = float(bird_frame.centery)
    bird_velocity = 0.0

    score = 0
    did_update_score = False
    pipe_spawn_timer = FIRST_PIPE_DELAY_FRAMES / FPS
    pipe_spawn_frames = BASE_PIPE_SPAWN_FRAMES
    pipe_speed = BASE_PIPE_SPEED
    pipe_spawn_interval_sec = max(pipe_spawn_frames / FPS, PIPE_SPACING_MIN / pipe_speed)
    pipe_gap_size = BASE_PIPE_GAP

    pipe_frames.clear()
    smoothed_arm_y = None
    last_smoothed_arm_y = None
    arm_quality_ok = False
    cached_left_arm_points = []
    cached_right_arm_points = []
    cached_hand_line_segments = []
    last_pose_seen_t = -1.0
    last_hands_process_t = 0.0
    last_gap_position = None

    replay_counter = 0.0
    game_clock = time.perf_counter()
    round_start_t = time.perf_counter()
    stage = 1
    game_is_running = True


reset_game()
game_is_running = False

pose_tracker = None
if POSE_AVAILABLE:
    pose_tracker = mp_pose.Pose(
        model_complexity=POSE_MODEL_COMPLEXITY,
        min_detection_confidence=POSE_MIN_DETECT_CONF,
        min_tracking_confidence=POSE_MIN_TRACK_CONF,
    )

hands_tracker = None
if HANDS_AVAILABLE:
    hands_tracker = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=HANDS_MODEL_COMPLEXITY,
        min_detection_confidence=HANDS_MIN_DETECT_CONF,
        min_tracking_confidence=HANDS_MIN_TRACK_CONF,
    )

try:
    while True:
        dt_sec = min(clock.tick_busy_loop(FPS) / 1000.0, 0.05)
        frame_scale = min(dt_sec * FPS, 2.0)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                shutdown()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                if not game_is_running:
                    reset_game()
                elif (time.perf_counter() - round_start_t) >= READY_COUNTDOWN_SECONDS:
                    bird_velocity = flap_impulse

        ret, frame = (False, None)
        rgb_frame = None
        if camera_ok:
            ret, frame = VID_CAP.read()
            if not ret:
                camera_ok = False
                print("Warning: webcam read failed. Falling back to keyboard.")
            else:
                rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        screen.blit(bg_img, (0, 0))

        pose_results = None
        hand_results = None
        now = time.perf_counter()
        in_countdown = game_is_running and ((now - round_start_t) < READY_COUNTDOWN_SECONDS)
        hand_detected = False
        hand_line_segments = cached_hand_line_segments
        left_arm_points = cached_left_arm_points
        right_arm_points = cached_right_arm_points
        arm_quality_ok = False

        if MP_AVAILABLE and camera_ok and ret and rgb_frame is not None and pose_tracker is not None:
            rgb_frame.flags.writeable = False
            pose_results = pose_tracker.process(rgb_frame)
            rgb_frame.flags.writeable = True

        if MP_AVAILABLE and camera_ok and ret and rgb_frame is not None and hands_tracker is not None:
            if (now - last_hands_process_t) >= HANDS_UPDATE_INTERVAL_SEC:
                rgb_frame.flags.writeable = False
                hand_results = hands_tracker.process(rgb_frame)
                rgb_frame.flags.writeable = True
                last_hands_process_t = now

        if (
            pose_results is not None
            and pose_results.pose_landmarks is not None
            and pose_results.pose_landmarks.landmark
        ):
            landmarks = pose_results.pose_landmarks.landmark

            ls = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            le = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
            lw = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
            rs = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            re = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
            rw = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]

            left_vis_ok = (
                ls.visibility > POSE_VISIBILITY_MIN
                and le.visibility > POSE_VISIBILITY_MIN
                and lw.visibility > POSE_VISIBILITY_MIN
            )
            right_vis_ok = (
                rs.visibility > POSE_VISIBILITY_MIN
                and re.visibility > POSE_VISIBILITY_MIN
                and rw.visibility > POSE_VISIBILITY_MIN
            )
            arm_quality_ok = left_vis_ok and right_vis_ok

            left_arm_points = [
                to_mirrored_screen(ls.x, ls.y),
                to_mirrored_screen(le.x, le.y),
                to_mirrored_screen(lw.x, lw.y),
            ]
            right_arm_points = [
                to_mirrored_screen(rs.x, rs.y),
                to_mirrored_screen(re.x, re.y),
                to_mirrored_screen(rw.x, rw.y),
            ]

            current_arm_y = (lw.y + rw.y) / 2.0
            if smoothed_arm_y is None:
                smoothed_arm_y = current_arm_y
            else:
                smoothed_arm_y = (ARM_SMOOTH_ALPHA * current_arm_y) + ((1.0 - ARM_SMOOTH_ALPHA) * smoothed_arm_y)

            if (
                game_is_running
                and not in_countdown
                and arm_quality_ok
                and last_smoothed_arm_y is not None
                and (now - last_flap_t) >= ARM_FLAP_COOLDOWN
            ):
                arm_up_distance = last_smoothed_arm_y - smoothed_arm_y
                arms_are_up = (lw.y < le.y + ARMS_UP_MARGIN) and (rw.y < re.y + ARMS_UP_MARGIN)
                if arm_up_distance > ARM_FLAP_THRESHOLD and arms_are_up:
                    bird_velocity = flap_impulse
                    last_flap_t = now

            last_smoothed_arm_y = smoothed_arm_y
            cached_left_arm_points = left_arm_points
            cached_right_arm_points = right_arm_points
            last_pose_seen_t = now
        else:
            if (
                last_pose_seen_t >= 0.0
                and (now - last_pose_seen_t) <= POSE_HOLD_SECONDS
                and len(cached_left_arm_points) == 3
                and len(cached_right_arm_points) == 3
            ):
                left_arm_points = cached_left_arm_points
                right_arm_points = cached_right_arm_points
                arm_quality_ok = True
            else:
                smoothed_arm_y = None
                last_smoothed_arm_y = None
                cached_left_arm_points = []
                cached_right_arm_points = []
                left_arm_points = []
                right_arm_points = []

        if hand_results is not None and hand_results.multi_hand_landmarks:
            if len(hand_results.multi_hand_landmarks) > 0:
                hand_detected = True
                hand_line_segments = []
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    hand_line_segments.extend(build_hand_line_segments(hand_landmarks))
                cached_hand_line_segments = hand_line_segments
        elif hand_results is not None:
            cached_hand_line_segments = []
            hand_line_segments = []

        if cached_hand_line_segments:
            hand_detected = True

        if not game_is_running:
            if hand_detected:
                replay_counter += frame_scale
                if replay_counter >= REPLAY_HOLD_FRAMES:
                    reset_game()
                    replay_counter = 0.0
            else:
                replay_counter = 0.0

        if game_is_running and not in_countdown:
            bird_velocity = min(bird_velocity + (gravity * dt_sec), MAX_FALL_SPEED)
            bird_y += bird_velocity * dt_sec
            bird_frame.centery = int(bird_y)
            if bird_frame.top < 0:
                bird_frame.top = 0
                bird_y = float(bird_frame.centery)
                bird_velocity = 0.0
            if bird_frame.bottom > WINDOW_HEIGHT:
                bird_frame.bottom = WINDOW_HEIGHT
                bird_y = float(bird_frame.centery)
                game_is_running = False

        if game_is_running and not in_countdown:
            for pf in pipe_frames:
                pf[0].x -= pipe_speed * dt_sec
                pf[1].x -= pipe_speed * dt_sec

        if len(pipe_frames) > 0 and pipe_frames[0][0].right < 0:
            pipe_frames.popleft()

        screen.blit(bird_img, bird_frame)

        draw_arm_polyline(screen, left_arm_points, (255, 90, 90))
        draw_arm_polyline(screen, right_arm_points, (90, 255, 90))
        for seg in hand_line_segments:
            if len(seg) >= 2:
                pygame.draw.lines(screen, (255, 255, 0), False, seg, 4)

        checker = True
        for pf in pipe_frames:
            if pf[0].left <= bird_frame.centerx <= pf[0].right:
                checker = False
                if not did_update_score:
                    score += 1
                    if score > high_score:
                        high_score = score
                        save_high_score(high_score)
                    did_update_score = True
            screen.blit(pipe_img, pf[1])
            screen.blit(pipe_img_flipped, pf[0])
        if checker:
            did_update_score = False

        bird_hitbox = bird_frame.inflate(-(bird_frame.width // 3), -(bird_frame.height // 3))
        if (
            game_is_running
            and not in_countdown
            and any(bird_hitbox.colliderect(pf[0]) or bird_hitbox.colliderect(pf[1]) for pf in pipe_frames)
        ):
            game_is_running = False

        if game_is_running and not in_countdown:
            pipe_spawn_timer -= dt_sec
            while pipe_spawn_timer <= 0:
                pipe_frames.append(make_pipe_pair())
                pipe_spawn_timer += pipe_spawn_interval_sec

        if game_is_running and not in_countdown and (now - game_clock) >= 12:
            stage += 1
            pipe_speed = min(pipe_speed + 20.0, 520.0)
            pipe_spawn_frames = max(62, pipe_spawn_frames - 5)
            pipe_spawn_interval_sec = max(pipe_spawn_frames / FPS, PIPE_SPACING_MIN / pipe_speed)
            pipe_gap_size = max(MIN_PIPE_GAP, pipe_gap_size - 4)
            game_clock = now

        stage_text = font_stage.render(f"Stage {stage}", True, (99, 245, 255))
        score_text = font_stage.render(f"Score: {score}", True, (99, 245, 255))
        high_score_text = font_hud.render(f"Best: {high_score}", True, (255, 255, 255))
        screen.blit(stage_text, (25, 18))
        screen.blit(score_text, (25, 64))
        screen.blit(high_score_text, (25, 112))

        if not MP_AVAILABLE or not camera_ok:
            msg = "Fallback mode: press SPACE to flap"
            color = (255, 255, 255)
        elif not arm_quality_ok:
            msg = "Raise both arms into frame (shoulders + elbows + wrists visible)"
            color = (255, 220, 170)
        else:
            msg = "Arm Flight Active"
            color = (180, 255, 180)
        hud = font_hud.render(msg, True, color)
        hr = hud.get_rect()
        hr.center = (WINDOW_WIDTH // 2, 30)
        screen.blit(hud, hr)

        if in_countdown and game_is_running:
            grace_left = max(0.0, READY_COUNTDOWN_SECONDS - (now - round_start_t))
            grace_text = font_grace.render(
                f"Get ready... {grace_left:.1f}s", True, (255, 255, 255)
            )
            gr = grace_text.get_rect()
            gr.center = (WINDOW_WIDTH // 2, 64)
            screen.blit(grace_text, gr)

        if not game_is_running:
            title = font_title.render("Flappy Bird Arms", True, (255, 255, 255))
            subtitle = font_subtitle.render(
                "Flap both arms up to fly | Show one hand to replay",
                True,
                (255, 255, 255),
            )
            tr = title.get_rect()
            tr.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 40)
            screen.blit(title, tr)
            sr = subtitle.get_rect()
            sr.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 10)
            screen.blit(subtitle, sr)
            best_text = font_hud.render(f"Highest Score: {high_score}", True, (255, 255, 255))
            br = best_text.get_rect()
            br.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 52)
            screen.blit(best_text, br)
            if hand_detected:
                progress = int(100 * replay_counter / REPLAY_HOLD_FRAMES)
                replay_text = font_hud.render(
                    f"Replay gesture: {progress}%",
                    True,
                    (180, 255, 180),
                )
                rr = replay_text.get_rect()
                rr.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 92)
                screen.blit(replay_text, rr)

        pygame.display.flip()
finally:
    if pose_tracker is not None:
        pose_tracker.close()
    if hands_tracker is not None:
        hands_tracker.close()
