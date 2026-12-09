from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

ROOT = Path(__file__).resolve().parent
TRIALS = ROOT / 'trials'
SEARCH_BEFORE = 2.5
SEARCH_AFTER = 1.5
BALL_THRESHOLD = 0.5
MOTION_THRESHOLD = 0.10
MAX_OFFSET = 3.0
PRE_IMPACT = 2.0
POST_IMPACT = 0.8
DT = 1/30
SMOOTH_SECONDS = 0.15

def detect_impact(ball):
    valid = ball['detected'].astype(str).str.strip().str.lower().isin(['true','1','1.0'])
    ball = ball.loc[valid].dropna(subset=['distance_cm','time_s']).sort_values('time_s')
    t = ball.time_s.to_numpy()
    d = ball.distance_cm.rolling(3, center=True, min_periods=1).median().to_numpy()
    baseline = d[t <= t[0]+0.5]
    if len(baseline)<5: raise ValueError('Insufficient ball baseline')
    d = d - np.median(baseline)
    for i in range(1,len(d)-4):
        seg=d[i:i+5]
        if d[i-1]<=BALL_THRESHOLD<d[i] and np.all(seg> BALL_THRESHOLD) and seg[-1]-seg[0]>1 and np.sum(np.diff(seg)>0)>=3 and t[i+4]-t[i]<0.25:
            return float(t[i])
    raise ValueError('No sustained ball movement detected')

def extract_motion(folder,cv2):
    video_path=folder/"video.mov"
    print("Opening video...")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise RuntimeError("Invalid video frame rate.")

    print(f"Video FPS: {fps:.2f}")
    print(f"Total frames: {frame_count}")

    ret, frame = cap.read()

    if not ret:
        raise RuntimeError("Cannot read first frame.")

    # Resize for easier ROI selection

    h, w = frame.shape[:2]
    scale = min(1.0, 800 / h, 1100 / w)

    def resize_frame(frame):
        return cv2.resize(
            frame,
            (int(w * scale), int(h * scale))
        )

    preview = resize_frame(frame)

    print("Draw a rectangle around the putter movement area.")
    print("Press ENTER to confirm.")

    x, y, rw, rh = map(int, cv2.selectROI(
        "Select putter movement area",
        preview,
        showCrosshair=True,
        fromCenter=False
    ))

    cv2.destroyAllWindows()

    if rw == 0 or rh == 0:
        raise RuntimeError("No ROI selected.")

    # ---------------- VIDEO MOTION ----------------

    print("Extracting video motion...")

    def prepare_frame(frame):
        frame = resize_frame(frame)
        roi = frame[y:y+rh, x:x+rw]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    previous = prepare_frame(frame)

    video_times = [0.0]
    motion_values = [0.0]

    frame_id = 1

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        current = prepare_frame(frame)

        diff = cv2.absdiff(current, previous)

        # Ignore small pixel fluctuations
        diff[diff < 12] = 0

        motion = np.mean(diff)

        video_times.append((frame_id - 0.5) / fps)
        motion_values.append(motion)

        previous = current
        frame_id += 1

        if frame_id % 100 == 0:
            print(f"Processed {frame_id} frames")

    cap.release()

    video_times = np.array(video_times)
    motion_values = np.array(motion_values)


    def smooth(signal, samples):
        samples = max(1, int(samples))
        return pd.Series(signal).rolling(
            samples,
            center=True,
            min_periods=1
        ).mean().to_numpy()

    video_motion = smooth(
        motion_values,
        fps * SMOOTH_SECONDS
    )


    pd.DataFrame({"time_s":video_times,"motion_intensity":motion_values,"smoothed_motion":video_motion}).to_csv(folder / "putter_motion.csv",index=False)

def track_ball(folder,cv2):
    VIDEO=str(folder/"video.mov")
    CALIBRATION=str(ROOT/"calibration_120x60.npy")
    OUTPUT_FOLDER=folder
    # Detection settings
    SEARCH_MARGIN = 180
    MIN_RADIUS_FACTOR = 0.55
    MAX_RADIUS_FACTOR = 1.50

    # Slow playback for checking
    PLAYBACK_DELAY_MS = 1

    # ==========================================
    # 2. OPEN VIDEO AND CALIBRATION
    # ==========================================

    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {VIDEO}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("Invalid video FPS")

    ok, first_frame = cap.read()

    if not ok:
        raise RuntimeError("Cannot read first frame")

    height, width = first_frame.shape[:2]

    matrix = np.load(CALIBRATION)

    # ==========================================
    # 3. SELECT INITIAL GOLF BALL
    # ==========================================

    print("Select the golf ball tightly.")
    print("Press ENTER after selection.")

    roi = cv2.selectROI(
        "Select Golf Ball",
        first_frame,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    x, y, w, h = map(int, roi)

    if w == 0 or h == 0:
        raise RuntimeError("No ball selected")

    previous_x = x + w / 2
    previous_y = y + h / 2

    # Expected ball radius in pixels
    expected_radius = (w + h) / 4

    min_radius = max(
        3,
        int(expected_radius * MIN_RADIUS_FACTOR)
    )

    max_radius = max(
        min_radius + 1,
        int(expected_radius * MAX_RADIUS_FACTOR)
    )

    print("Expected ball radius:",
          round(expected_radius, 1), "pixels")

    # ==========================================
    # 4. CREATE OUTPUT VIDEO
    # ==========================================

    video_writer = cv2.VideoWriter(
        str(OUTPUT_FOLDER / "ball_tracking_preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not video_writer.isOpened():
        raise RuntimeError(
            "Could not create output video"
        )

    # ==========================================
    # 5. TRACK THE BALL
    # ==========================================

    records = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_number = 0

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Reduce noise from carpet texture
        blurred = cv2.GaussianBlur(
            gray,
            (9, 9),
            2
        )

        # Search around last known ball position
        x1 = max(
            0,
            int(previous_x - SEARCH_MARGIN)
        )

        y1 = max(
            0,
            int(previous_y - SEARCH_MARGIN)
        )

        x2 = min(
            width,
            int(previous_x + SEARCH_MARGIN)
        )

        y2 = min(
            height,
            int(previous_y + SEARCH_MARGIN)
        )

        search = blurred[y1:y2, x1:x2]

        detected = False
        detected_radius = np.nan

        if search.size > 0:

            circles = cv2.HoughCircles(
                search,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(15, int(expected_radius * 2)),
                param1=100,
                param2=25,
                minRadius=min_radius,
                maxRadius=max_radius
            )

            candidates = []

            if circles is not None:

                for circle in circles[0]:

                    cx, cy, radius = circle

                    global_x = x1 + cx
                    global_y = y1 + cy

                    distance = np.sqrt(
                        (global_x - previous_x)**2 +
                        (global_y - previous_y)**2
                    )

                    candidates.append(
                        (
                            distance,
                            global_x,
                            global_y,
                            radius
                        )
                    )

            if candidates:

                candidates.sort(
                    key=lambda item: item[0]
                )

                distance, cx, cy, radius = (
                    candidates[0]
                )

                previous_x = float(cx)
                previous_y = float(cy)

                detected_radius = float(radius)
                detected = True

        # ======================================
        # 6. CONVERT POSITION TO CENTIMETRES
        # ======================================

        time_s = frame_number / fps

        if detected:

            point = np.array(
                [[[previous_x, previous_y]]],
                dtype=np.float32
            )

            real = cv2.perspectiveTransform(
                point,
                matrix
            )[0][0]

            x_cm = float(real[0])
            y_cm = float(real[1])

            # Draw red circle around detected ball
            cv2.circle(
                frame,
                (
                    int(previous_x),
                    int(previous_y)
                ),
                int(detected_radius),
                (0, 0, 255),
                2
            )

            cv2.circle(
                frame,
                (
                    int(previous_x),
                    int(previous_y)
                ),
                3,
                (0, 255, 0),
                -1
            )

            status = "BALL DETECTED"

        else:

            x_cm = np.nan
            y_cm = np.nan

            status = "BALL NOT DETECTED"

        # ======================================
        # 7. SAVE FRAME MEASUREMENTS
        # ======================================

        records.append({
            "frame": frame_number,
            "time_s": time_s,
            "x_px": previous_x if detected else np.nan,
            "y_px": previous_y if detected else np.nan,
            "x_cm": x_cm,
            "y_cm": y_cm,
            "radius_px": detected_radius,
            "detected": detected
        })

        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        # Save annotated video
        video_writer.write(frame)

        # Display slowed playback
        cv2.imshow(
            "Ball Tracking V4",
            frame
        )

        key = cv2.waitKey(
            PLAYBACK_DELAY_MS
        ) & 0xFF

        if key == ord("q"):
            raise RuntimeError("Tracking cancelled; rerun trial")
            break

        frame_number += 1

    # ==========================================
    # 8. CLOSE VIDEO
    # ==========================================

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

    # ==========================================
    # 9. ANALYSE TRACKING DATA
    # ==========================================

    df = pd.DataFrame(records)

    valid = df.dropna(
        subset=["x_cm", "y_cm"]
    )

    if valid.empty:

        df.to_csv(
            OUTPUT_FOLDER / "ball.csv",
            index=False
        )

        raise RuntimeError(
            "No ball positions detected"
        )

    start_x = valid.iloc[0]["x_cm"]
    start_y = valid.iloc[0]["y_cm"]

    # Straight-line displacement from start
    df["distance_cm"] = np.sqrt(
        (df["x_cm"] - start_x)**2 +
        (df["y_cm"] - start_y)**2
    )

    df.to_csv(
        OUTPUT_FOLDER / "ball.csv",
        index=False
    )

    # ==========================================

def synchronize(folder,trial):
    imu = pd.read_csv(folder / "imu.csv")
    ball = pd.read_csv(folder / "ball.csv")
    motion = pd.read_csv(folder / "putter_motion.csv")

    # ---------- PREPARE IMU ----------

    imu_t = (
        imu["time_ms"] - imu["time_ms"].iloc[0]
    ).to_numpy() / 1000

    gyro = np.sqrt(
        imu["gx"]**2 +
        imu["gy"]**2 +
        imu["gz"]**2
    )

    gyro = gyro.rolling(
        5, center=True, min_periods=1
    ).mean().to_numpy()

    # ---------- PREPARE VIDEO MOTION ----------

    video_t = motion["time_s"].to_numpy()
    video_motion = motion["smoothed_motion"].to_numpy()


    impact = detect_impact(ball)
    # ---------- LOCAL SEARCH WINDOW ----------

    window_start = impact - PRE_IMPACT
    window_end = impact + POST_IMPACT

    print(f"Local window: {window_start:.3f} to {window_end:.3f} s")

    # ---------- CORRELATION SEARCH ----------

    offsets = np.arange(
        -MAX_OFFSET,
        MAX_OFFSET + DT / 2,
        DT
    )

    def correlation_search(start, end):

        t = np.arange(start, end, DT)

        v = np.interp(
            t, video_t, video_motion,
            left=np.nan, right=np.nan
        )

        scores = []

        for offset in offsets:

            g = np.interp(
                t + offset, imu_t, gyro,
                left=np.nan, right=np.nan
            )

            mask = np.isfinite(v) & np.isfinite(g)

            if (
                mask.sum() < 20
                or mask.mean() < 0.9
                or np.std(v[mask]) < 1e-10
                or np.std(g[mask]) < 1e-10
            ):
                scores.append(np.nan)
                continue

            r = np.corrcoef(
                v[mask], g[mask]
            )[0, 1]

            scores.append(r)

        scores = np.array(scores)

        if not np.isfinite(scores).any():
            raise ValueError("No valid correlation candidates.")

        best = np.nanargmax(scores)

        return offsets[best], scores[best], scores

    global_offset, global_r, global_scores = correlation_search(
        video_t[0], video_t[-1]
    )

    local_offset, local_r, local_scores = correlation_search(
        window_start, window_end
    )

    print("\nGLOBAL SYNCHRONIZATION")
    print(f"Offset: {global_offset:.3f} s")
    print(f"Correlation: {global_r:.3f}")

    print("\nLOCAL SYNCHRONIZATION")
    print(f"Offset: {local_offset:.3f} s")
    print(f"Correlation: {local_r:.3f}")

    # ---------- NORMALIZATION ----------

    def normalize(x):
        maximum = np.nanmax(np.abs(x))
        return x / maximum if maximum > 0 else x

    g_norm = normalize(gyro)
    v_norm = normalize(video_motion)

    # ---------- PLOTS ----------

    fig, ax = plt.subplots(4, 1, figsize=(13, 12))

    # Global alignment

    ax[0].plot(
        imu_t - global_offset,
        g_norm, label="Aligned IMU"
    )
    ax[0].plot(
        video_t, v_norm, label="Video motion"
    )
    ax[0].set_title(
        f"Global synchronization: {global_offset:.3f} s"
    )

    # Local alignment

    ax[1].plot(
        imu_t - local_offset,
        g_norm, label="Aligned IMU"
    )
    ax[1].plot(
        video_t, v_norm, label="Video motion"
    )
    ax[1].set_title(
        f"Local synchronization: {local_offset:.3f} s"
    )

    # Zoomed stroke

    ax[2].plot(
        imu_t - local_offset,
        g_norm, label="Aligned IMU"
    )
    ax[2].plot(
        video_t, v_norm, label="Video motion"
    )
    ax[2].set_xlim(
        window_start - 0.3,
        window_end + 0.3
    )
    ax[2].set_title("Zoomed putting stroke")

    for a in ax[:3]:

        a.axvspan(
            window_start, window_end,
            alpha=0.12, color="blue"
        )

        a.axvline(
            impact, color="red",
            linestyle="--", label="Estimated impact"
        )

        a.set_xlabel("Video time (s)")
        a.set_ylabel("Normalized motion")
        a.legend()
        a.grid(alpha=0.3)

    # Correlation comparison

    ax[3].plot(
        offsets, global_scores,
        label="Global correlation"
    )
    ax[3].plot(
        offsets, local_scores,
        label="Local correlation"
    )

    ax[3].axvline(
        global_offset,
        linestyle="--", color="blue"
    )
    ax[3].axvline(
        local_offset,
        linestyle="--", color="orange"
    )

    ax[3].set_title("Offset search comparison")
    ax[3].set_xlabel("Offset (s)")
    ax[3].set_ylabel("Correlation")
    ax[3].legend()
    ax[3].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        folder / "pipeline_sync.png",
        dpi=180
    )

    # ---------- SAVE RESULTS ----------

    result = pd.DataFrame([{
        "trial": trial,
        "estimated_impact_s": impact,
        "global_offset_s": global_offset,
        "global_correlation": global_r,
        "local_offset_s": local_offset,
        "local_correlation": local_r,
        "local_window_start_s": window_start,
        "local_window_end_s": window_end
    }])

    result.to_csv(
        folder / "pipeline_sync.csv",
        index=False
    )

    print("\nSaved sync_comparison.png")
    print("Saved sync_results.csv")


    plt.show(block=False)
    plt.pause(0.2)
    flags=[]
    if abs(global_offset-local_offset)>0.3: flags.append('global/local disagreement')
    if local_r<0.7: flags.append('weak local correlation')
    if abs(local_offset)>=MAX_OFFSET-DT: flags.append('search boundary')
    if any(np.isfinite(local_scores) & (abs(offsets-local_offset)>0.5) & (local_scores>local_r-0.08)): flags.append('competing correlation peak')
    print('Sync warnings:', ', '.join(flags) or 'none')
    choice=input('Enter accepted offset in seconds, or press Enter to accept local estimate: ').strip()
    if not choice and flags: raise ValueError('Ambiguous synchronization: rerun and enter verified offset')
    accepted=float(choice) if choice else float(local_offset)
    if not np.isfinite(accepted): raise ValueError('Invalid offset')
    return accepted, dict(global_offset_s=global_offset, local_offset_s=local_offset, global_correlation=global_r, local_correlation=local_r, accepted_correlation=float(np.interp(accepted,offsets,local_scores,left=np.nan,right=np.nan)), sync_flags='; '.join(flags), sync_manual_override=bool(choice))

def segment(folder,trial,offset,sync_info):
    # Load data
    imu = pd.read_csv(folder / "imu.csv")
    ball = pd.read_csv(folder / "ball.csv")

    imu["time_s"] = (
        imu["time_ms"] - imu["time_ms"].iloc[0]
    ) / 1000

    imu["aligned_time"] = imu["time_s"] - offset

    # Keep valid ball detections
    valid = ball["detected"].astype(str).str.lower().isin(
        ["true", "1", "1.0"]
    )
    ball = ball[valid].dropna(subset=["distance_cm", "time_s"]).copy()
    ball = ball.sort_values("time_s").reset_index(drop=True)

    # Smooth ball displacement
    ball["smooth_distance"] = (
        ball["distance_cm"]
        .rolling(3, center=True, min_periods=1)
        .median()
    )


    impact = detect_impact(ball)
    # Select candidate stroke window
    stroke = imu[
        (imu["aligned_time"] >= impact - SEARCH_BEFORE)
        & (imu["aligned_time"] <= impact + SEARCH_AFTER)
    ].copy().reset_index(drop=True)

    if len(stroke) < 10:
        raise ValueError("Not enough IMU data in stroke window.")

    t = stroke["aligned_time"].to_numpy()

    # Smooth all three gyroscope axes
    dt = np.median(np.diff(t))
    smooth_samples = max(3, int(0.08 / dt))
    smooth_samples |= 1

    axes = ["gx", "gy", "gz"]

    for axis in axes:
        stroke[axis + "_smooth"] = (
            stroke[axis]
            .rolling(smooth_samples, center=True, min_periods=1)
            .mean()
        )

    # Remove stationary baseline bias if a quiet segment is available.
    baseline = stroke.loc[stroke.aligned_time < impact-2.0, axes]
    bias_ok = len(baseline)>=5 and np.max(baseline.std())<2 and np.linalg.norm(baseline.mean())<5
    if bias_ok:
        for a in axes:
            stroke[a] -= baseline[a].median()
            stroke[a+'_smooth'] -= baseline[a].median()
    # Find dominant stroke axis using pre-impact data
    pre = stroke[
        (stroke["aligned_time"] >= impact - 1.5)
        & (stroke["aligned_time"] <= impact)
    ]

    axis = max(
        axes,
        key=lambda a: pre[a + "_smooth"].std()
    )

    g = stroke[axis + "_smooth"].to_numpy()

    print(f"Dominant stroke axis: {axis}")

    # Motion magnitude
    speed = np.sqrt(
        stroke["gx_smooth"]**2
        + stroke["gy_smooth"]**2
        + stroke["gz_smooth"]**2
    ).to_numpy()

    near_impact = np.abs(t - impact) <= 1.5

    threshold = max(
        3.0,
        MOTION_THRESHOLD * np.max(speed[near_impact])
    )

    # Find candidate direction reversals before impact
    candidates = []

    for i in range(1, len(g)):
        if not (impact - 1.5 < t[i] < impact - 0.08):
            continue

        if g[i-1] * g[i] <= 0:
            before = (t >= t[i] - 0.4) & (t < t[i])
            after = (t > t[i]) & (t <= t[i] + 0.4)

            if before.any() and after.any():
                a = np.mean(g[before])
                b = np.mean(g[after])

                if a * b < 0:
                    score = min(abs(a), abs(b))
                    candidates.append((score, i))

    if not candidates:
        raise ValueError("No reliable direction reversal found.")

    score, transition_idx = max(candidates)

    if score < 2.0:
        raise ValueError("Direction reversal is too weak.")

    transition = t[transition_idx]

    # Find stroke start by searching backwards
    # for a sustained stationary period
    quiet_samples = max(2, int(0.15 / dt))

    start_idx = None

    for i in range(transition_idx, quiet_samples - 1, -1):
        if np.all(speed[i-quiet_samples:i] < threshold):
            start_idx = i
            break

    # Find stroke end after impact
    impact_idx = np.searchsorted(t, impact)
    end_idx = None

    for i in range(impact_idx, len(t) - quiet_samples):
        if np.all(speed[i:i+quiet_samples] < threshold):
            end_idx = i
            break

    if start_idx is None or end_idx is None:
        raise ValueError(
            "Could not identify stationary stroke boundaries."
        )

    start = t[start_idx]
    end = t[end_idx]

    if not start < transition < impact < end:
        raise ValueError("Invalid stroke event order.")

    # Calculate performance metrics
    backswing = transition - start
    forward = impact - transition
    follow_through = end - impact
    tempo = backswing / forward

    stroke_mask = (t >= start) & (t <= end)
    back_mask = (t >= start) & (t <= transition)
    follow_mask = (t >= impact) & (t <= end)

    raw_speed = np.sqrt(
        stroke["gx"]**2
        + stroke["gy"]**2
        + stroke["gz"]**2
    ).to_numpy()

    result = {
        "trial": trial,
        "offset_s": offset,
        "dominant_axis": axis,
        "stroke_start_s": start,
        "transition_s": transition,
        "impact_s": impact,
        "stroke_end_s": end,
        "backswing_duration_s": backswing,
        "forward_duration_s": forward,
        "follow_through_duration_s": follow_through,
        "tempo_ratio": tempo,
        "total_stroke_duration_s": end - start,
        "peak_gyro_total_deg_s": np.max(raw_speed[stroke_mask]),
        "impact_gyro_total_deg_s": np.interp(
            impact, t, raw_speed
        ),
        "backswing_axis_excursion_deg": abs(
            np.trapz(g[back_mask], t[back_mask])
        ),
        "follow_through_axis_excursion_deg": abs(
            np.trapz(g[follow_mask], t[follow_mask])
        ),
        "ball_distance_cm": ball.loc[
            ball["time_s"] >= ball["time_s"].max() - 0.5,
            "distance_cm"
        ].median()
    }


    # Integrate with interpolated phase endpoints.
    def excursion(lo, hi):
        inside=(t>lo)&(t<hi)
        tt=np.r_[lo,t[inside],hi]
        gg=np.interp(tt,t,g)
        return abs(np.trapz(gg,tt))
    back=excursion(start,transition)
    follow=excursion(impact,end)
    final=ball.loc[ball.time_s>=ball.time_s.max()-0.5,'distance_cm']
    initial=ball.loc[(ball.time_s>=impact)&(ball.time_s<=impact+0.2)]
    acc=np.linalg.norm(stroke.loc[stroke_mask,['ax','ay','az']].to_numpy(),axis=1)
    result.update(backswing_axis_excursion_deg=back, follow_through_axis_excursion_deg=follow,
        forward_axis_excursion_deg=excursion(transition,impact), backswing_excursion_pct=100*back/(back+follow) if back+follow else np.nan,
        preimpact_peak_gyro_deg_s=float(np.max(raw_speed[(t>=transition)&(t<=impact)])),
        mean_forward_gyro_deg_s=float(np.mean(raw_speed[(t>=transition)&(t<=impact)])),
        accel_variation_rms_g=float(np.std(acc)), gyro_bias_corrected=bool(bias_ok),
        initial_ball_speed_cm_s=float(np.polyfit(initial.time_s,initial.distance_cm,1)[0]) if len(initial)>=4 else np.nan,
        final_distance_range_cm=float(final.max()-final.min()), final_ball_stable=bool(len(final)>=5 and final.max()-final.min()<=1),
        ball_detection_rate_pct=100*len(ball)/len(pd.read_csv(folder/'ball.csv')))
    result.update(sync_info)
    # Plot stroke segmentation
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    ax[0].plot(t, g, label=f"Signed {axis}")
    ax[0].axhline(0, color="grey", linestyle="--")
    ax[0].set_ylabel("Angular velocity (deg/s)")
    ax[0].legend()

    ax[1].plot(t, speed, label="Total angular velocity")
    ax[1].axhline(
        threshold, color="grey",
        linestyle="--", label="Motion threshold"
    )
    ax[1].set_ylabel("Angular velocity (deg/s)")
    ax[1].legend()

    ax[2].plot(
        ball["time_s"],
        ball["distance_cm"],
        label="Ball displacement"
    )
    ax[2].set_ylabel("Displacement (cm)")
    ax[2].set_xlabel("Video time (s)")
    ax[2].legend()

    for a in ax:
        a.axvspan(start, transition, color="blue", alpha=0.10)
        a.axvspan(transition, impact, color="orange", alpha=0.15)
        a.axvspan(impact, end, color="green", alpha=0.12)

        a.axvline(start, color="blue", linestyle="--")
        a.axvline(transition, color="orange", linestyle="--")
        a.axvline(impact, color="red", linestyle="--")
        a.axvline(end, color="green", linestyle="--")

        a.set_xlim(impact - SEARCH_BEFORE, impact + SEARCH_AFTER)
        a.grid(alpha=0.2)

    fig.suptitle(
        f"{trial} - Stroke segmentation | Tempo {tempo:.2f}:1"
    )

    plt.tight_layout()
    plt.savefig(folder / "pipeline_stroke.png", dpi=180)
    plt.show(block=False)
    plt.pause(0.2)

    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial')
    parser.add_argument('--new',action='store_true',help='Generate both video CSVs again')
    args=parser.parse_args()
    print('Available trials:', ', '.join(x.name for x in sorted(TRIALS.glob('putt_*'))))
    trial=args.trial or input('Trial ID (e.g. putt_001): ').strip()
    folder=TRIALS/trial
    if not folder.is_dir() or not (folder/'imu.csv').exists(): raise ValueError('Trial folder or imu.csv missing')
    if args.new or not (folder/'ball.csv').exists():
        import cv2
        track_ball(folder,cv2)
    if args.new or not (folder/'putter_motion.csv').exists():
        import cv2
        extract_motion(folder,cv2)
    offset,info=synchronize(folder,trial)
    result=segment(folder,trial,offset,info)
    for k,v in result.items(): print(f'{k}: {v}')
    pd.DataFrame([result]).to_csv(folder/'pipeline_features.csv',index=False)
    rows=[pd.read_csv(f) for f in sorted(TRIALS.glob('putt_*/pipeline_features.csv'))]
    pd.concat(rows,ignore_index=True).to_csv(TRIALS/'all_putts_pipeline.csv',index=False)
    print('Saved pipeline_features.csv and trials/all_putts_pipeline.csv')
    plt.show()

if __name__=='__main__':
    main()
