
import streamlit as st
import pandas as pd
from pathlib import Path
import subprocess
import sys
import os
import re
import queue
import threading
import time

# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Birdie Studio",
    page_icon="⛳",
    layout="wide"
)

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Pacifico&display=swap');
.stApp {background:#F3EBDD;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {font-family:'DM Sans',sans-serif;}
.birdie-script {font-family:'Pacifico','Brush Script MT',cursive; font-weight:400;}
.birdie-hero {background:#033326;color:#F3EBDD;padding:3rem 2rem;border-radius:18px;margin-bottom:1.5rem;}
.birdie-hero .birdie-script {font-size:clamp(32px,5vw,64px);line-height:1.5;}
.birdie-kicker {font-size:11px;letter-spacing:3px;text-transform:uppercase;}
[data-testid="stMetric"] {background:#FAF7F0;border:1px solid #ded8cb;border-radius:12px;padding:16px;}
[data-testid="stSidebar"] [data-testid="stButton"] button {width:100%; min-height:48px; justify-content:flex-start; text-align:left; border:0; padding:0.8rem 1rem; border-radius:10px; font-family:'DM Sans',sans-serif; font-size:1rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {background:transparent;color:#F3EBDD;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:#365747;color:#F3EBDD;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#365747;color:#F3EBDD;}
</style>""", unsafe_allow_html=True)
st.sidebar.markdown("""<div style="text-align:center;padding:12px 0 24px"><div class="birdie-script" style="font-size:42px">Birdie</div><div class="birdie-kicker">S T U D I O</div></div>""",unsafe_allow_html=True)
pages = ["New Putt", "Overview", "My Stroke", "Practice Studio", "My Progress", "Distance Lab", "About"]
if "birdie_page" not in st.session_state:
    st.session_state.birdie_page = "Overview"
for name in pages:
    if st.sidebar.button(name, key="nav_"+name, type="primary" if st.session_state.birdie_page == name else "secondary", width="stretch"):
        st.session_state.birdie_page = name
        st.rerun()
page = st.session_state.birdie_page
st.sidebar.divider()


# --------------------------------------------------
# 2. Load processed putting data
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "trials" / "all_putts_pipeline.csv"

def run_live(command, reply, on_line, timeout, env=None):
    """Stream subprocess output while keeping all Streamlit calls on the UI thread."""
    lines = []
    q = queue.Queue()
    with subprocess.Popen(command, cwd=BASE_DIR, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as proc:
        def reader():
            for line in proc.stdout:
                q.put(line)
            q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            proc.stdin.write(reply)
            proc.stdin.close()
            deadline = time.monotonic() + timeout
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("Operation timed out. Check the recording or OpenCV windows.")
                try:
                    line = q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                lines.append(line)
                on_line(line, lines)
            return proc.wait(timeout=5), "".join(lines)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if page == "New Putt":
    st.title("New putt")
    st.caption("Record, upload and review a single stroke without using Terminal.")
    root = BASE_DIR / "trials"
    root.mkdir(exist_ok=True)
    st.subheader("1. Record your stroke")
    st.write("Connect the Arduino, close Serial Monitor and start your phone video. Press Record, then wait for the red recording signal before making your sync gesture. Pause, putt and let the ball stop. Keep filming until recording finishes.")
    st.caption("Camera moved? Recalibrate before recording. Keep the tripod fixed.")
    if st.button("Record IMU · 20 seconds", type="primary"):
        before = set(root.glob("putt_*"))
        status = st.empty()
        status.info("Connecting to Arduino… please wait.")
        timer = st.empty()
        bar = st.progress(0)
        with st.expander("Live recording log"):
            log = st.empty()
        def recording_line(line, lines):
            if "Arduino connected." in line:
                status.info("Arduino connected. Preparing recording…")
            if "RECORDING STARTED!" in line:
                status.error("🔴 RECORDING — make your sync gesture, pause, then putt.")
                timer.metric("Seconds remaining", "20")
            match = re.search(r"(\d+(?:\.\d+)?) / 20 s", line)
            if match:
                elapsed = float(match.group(1))
                timer.metric("Seconds remaining", str(max(0, 20-int(elapsed))))
                bar.progress(min(1.0, elapsed/20))
            log.code("".join(lines), language="text")
        try:
            code, output = run_live([sys.executable, "-u", str(BASE_DIR/"record_imu_v3.py")], "\n", recording_line, 45)
            st.session_state.record_log = output
            created = sorted(set(root.glob("putt_*")) - before)
            if code == 0 and len(created) == 1 and (created[0]/"imu.csv").exists():
                st.session_state.new_trial = created[0].name
                status.success(f"IMU saved: {created[0].name}. Stop the phone recording now.")
                if "QUALITY CHECK: WARNING" in output:
                    st.warning("Recording quality warning. Review the recording log before using this trial.")
                bar.progress(1.0)
            else:
                status.error("Recording did not complete successfully. Check the log.")
        except Exception as exc:
            status.error(str(exc))
    if st.session_state.get("record_log"):
        with st.expander("Last recording summary and full log"):
            st.code(st.session_state.record_log, language="text")
    st.subheader("2. Add phone video")
    candidates = sorted((p.name for p in root.glob("putt_*") if (p/"imu.csv").exists()), reverse=True)
    if not candidates:
        st.info("Record an IMU trial first.")
        st.stop()
    default = st.session_state.get("new_trial", candidates[0])
    chosen = st.selectbox("Trial to process", candidates, index=candidates.index(default) if default in candidates else 0, key="capture_"+default)
    folder = root / chosen
    st.success(f"IMU data available · {chosen}")
    if (folder/"video.mov").exists():
        st.success("Phone video available")
    else:
        upload = st.file_uploader("Original phone video", type=["mov", "mp4"], key="video_"+chosen)
        if upload is not None and st.button("Save video"):
            with (folder/"video.mov").open("xb") as f:
                f.write(upload.getbuffer())
            st.rerun()
    st.subheader("3. Process and review")
    st.write("OpenCV windows will appear on your Mac. Select the ball and putter region, pressing Enter after each selection.")
    for filename, label in [("ball.csv", "Ball tracking data"), ("putter_motion.csv", "Putter motion data")]:
        if (folder/filename).exists():
            st.caption("✓ " + label + " available")
    if (folder/"pipeline_sync.png").exists():
        with st.expander("Inspect synchronisation graph", expanded=not (folder/"pipeline_features.csv").exists()):
            st.image(str(folder/"pipeline_sync.png"))
    manual = st.text_input("Verified offset in seconds (leave blank for unambiguous automatic alignment)", key="offset_"+chosen)
    regenerate = st.checkbox("Regenerate video tracking using current calibration", key="regen_"+chosen, help="Use only for unprocessed trials recorded with the current camera setup.")
    if (folder/"pipeline_features.csv").exists():
        st.success("Your putt is ready. Stroke analysis is available.")
        if st.button("View my stroke →", type="primary"):
            st.session_state.review_trial = chosen
            st.session_state.birdie_page = "My Stroke"
            st.rerun()
    elif st.button("Process putt", disabled=not (folder/"video.mov").exists(), type="primary"):
        status = st.empty()
        status.info("Processing… check your desktop for OpenCV selection windows.")
        with st.expander("Live processing log"):
            log = st.empty()
        def processing_line(line, lines):
            if "Select the golf ball" in line:
                status.info("Select the golf ball in the OpenCV window, then press Enter.")
            elif "Draw a rectangle" in line:
                status.info("Select the putter movement region, then press Enter.")
            elif "Extracting video motion" in line:
                status.info("Extracting putter motion…")
            elif "GLOBAL SYNCHRONIZATION" in line:
                status.info("Synchronising camera and IMU signals…")
            elif "Dominant stroke axis" in line:
                status.info("Segmenting stroke and extracting features…")
            log.code("".join(lines), language="text")
        try:
            if manual.strip():
                import math
                if not math.isfinite(float(manual)):
                    raise ValueError("Offset must be finite.")
            command = [sys.executable, "-u", str(BASE_DIR/"putting_pipeline.py"), "--trial", chosen]
            if regenerate:
                command.append("--new")
            code, output = run_live(command, manual.strip()+"\n", processing_line, 300, dict(os.environ, MPLBACKEND="Agg"))
            st.session_state["process_log_"+chosen] = output
            if code == 0 and (folder/"pipeline_features.csv").exists():
                st.rerun()
            else:
                status.error("Processing needs attention. Inspect the log and synchronisation graph before retrying.")
                if (folder/"pipeline_sync.png").exists():
                    st.image(str(folder/"pipeline_sync.png"))
        except Exception as exc:
            status.error(str(exc))
    if st.session_state.get("process_log_"+chosen):
        with st.expander("Full processing log"):
            st.code(st.session_state["process_log_"+chosen], language="text")
    st.caption("Assisted post-stroke processing: phone video transfer and manual quality checks remain necessary.")
    st.stop()


if not DATA_PATH.exists():
    st.error("Putting dataset not found.")
    st.stop()

df = pd.read_csv(DATA_PATH)

df = df.dropna(
    subset=["ball_distance_cm", "tempo_ratio",
            "backswing_excursion_pct"]
)

if df.empty:
    st.warning("No valid putting trials available.")
    st.stop()

# --------------------------------------------------
# 3. Trial selection
# --------------------------------------------------

st.sidebar.header("Practice settings")

selected_trial = st.sidebar.selectbox(
    "Select putting trial",
    df["trial"].unique(),
    key="review_select_"+str(st.session_state.get("review_trial", "default")),
    index=list(df["trial"].unique()).index(st.session_state.get("review_trial")) if st.session_state.get("review_trial") in df["trial"].unique() else 0
)

target_distance = st.sidebar.slider(
    "Target distance (cm)",
    min_value=10,
    max_value=120,
    value=80,
    step=5
)

trial = df[df["trial"] == selected_trial].iloc[0]

distance = float(trial["ball_distance_cm"])
tempo = float(trial["tempo_ratio"])
back_pct = float(trial["backswing_excursion_pct"])
follow_pct = 100 - back_pct

distance_error = distance - target_distance

if page == 'Overview':
    st.markdown("""<div class="birdie-hero"><div class="birdie-kicker">The art of putting</div><div class="birdie-script">Find your rhythm.</div><div>A little better with every putt.</div></div>""",unsafe_allow_html=True)
    st.subheader(f"Your selected stroke: {selected_trial}")
    a,b,c = st.columns(3)
    a.metric("Measured distance", f"{distance:.1f} cm")
    b.metric("Tempo", f"{tempo:.2f} : 1")
    c.metric("Stroke balance", f"{back_pct:.0f} : {follow_pct:.0f}")
    st.markdown("### Your putting space")
    st.write("Use My Stroke to review your movement, Practice Studio to explore technique, My Progress to compare trials, and Distance Lab to explore distance predictions.")
    st.caption("Choose a trial and target distance in the sidebar.")

elif page == 'My Stroke':
    st.header(f"Stroke analysis — {selected_trial}")

    # --------------------------------------------------
    # 4. Distance performance
    # --------------------------------------------------

    st.subheader("Distance control")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Target distance",
        f"{target_distance} cm"
    )

    col2.metric(
        "Measured distance",
        f"{distance:.1f} cm"
    )

    col3.metric(
        "Difference from target",
        f"{distance_error:+.1f} cm"
    )

    if abs(distance_error) <= 5:
        st.success("Your putt finished close to the target.")
    elif distance_error > 0:
        st.info("Your putt travelled beyond the target.")
    else:
        st.info("Your putt finished short of the target.")

    st.divider()

    # --------------------------------------------------
    # 5. Tempo and stroke balance
    # --------------------------------------------------

    st.subheader("Stroke technique")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Tempo ratio", f"{tempo:.2f} : 1")
        st.caption("Training reference: approximately 2:1")

        if 1.8 <= tempo <= 2.2:
            st.success("Your tempo is close to the reference.")
        elif tempo < 1.8:
            st.info(
                "Your backswing is relatively short in duration "
                "compared with your forward swing."
            )
        else:
            st.info(
                "Your backswing is relatively long in duration "
                "compared with your forward swing."
            )

    with col2:
        st.metric(
            "Angular stroke balance",
            f"{back_pct:.0f} : {follow_pct:.0f}"
        )

        st.caption("Training reference: approximately 60:40")

        if 0 <= back_pct <= 100:
            st.progress(back_pct / 100)

        if 55 <= back_pct <= 65:
            st.success("Your stroke balance is close to the reference.")
        elif back_pct > 65:
            st.info(
                "Your backswing excursion is relatively large "
                "compared with your follow-through."
            )
        else:
            st.info(
                "Your follow-through excursion is relatively large "
                "compared with your backswing."
            )

    st.caption(
        "Stroke balance is estimated from angular excursion, "
        "rather than direct putterhead travel distance."
    )

    st.divider()

    # --------------------------------------------------
    # 6. Stroke phase durations
    # --------------------------------------------------

    st.subheader("Stroke phases")

    phase_data = pd.DataFrame({
        "Phase": ["Backswing", "Forward", "Follow-through"],
        "Duration (s)": [
            trial["backswing_duration_s"],
            trial["forward_duration_s"],
            trial["follow_through_duration_s"]
        ]
    })

    st.bar_chart(
        phase_data,
        x="Phase",
        y="Duration (s)"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Backswing",
        f"{trial['backswing_duration_s']:.2f} s"
    )

    col2.metric(
        "Forward",
        f"{trial['forward_duration_s']:.2f} s"
    )

    col3.metric(
        "Follow-through",
        f"{trial['follow_through_duration_s']:.2f} s"
    )

    st.divider()

    # --------------------------------------------------
    # 7. Additional motion features
    # --------------------------------------------------

    with st.expander("Detailed stroke metrics"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Pre-impact peak angular velocity",
            f"{trial['preimpact_peak_gyro_deg_s']:.1f} °/s"
        )

        col2.metric(
            "Mean forward angular velocity",
            f"{trial['mean_forward_gyro_deg_s']:.1f} °/s"
        )

        col3.metric(
            "Acceleration variation",
            f"{trial['accel_variation_rms_g']:.4f} g"
        )

    # --------------------------------------------------
    # 8. Data quality
    # --------------------------------------------------

    with st.expander("Recording quality"):

        st.write(
            "Ball detection rate:",
            f"{trial['ball_detection_rate_pct']:.1f}%"
        )

        st.write(
            "Synchronisation correlation:",
            f"{trial['accepted_correlation']:.3f}"
        )

        flags = trial.get("sync_flags", "")

        if pd.notna(flags) and str(flags).strip():
            st.warning(str(flags))
        else:
            st.success("No synchronisation flags recorded.")

        if str(trial.get("final_ball_stable", "")).lower() == "false":
            st.warning(
                "The final ball position may not be stable. "
                "Interpret the measured distance with caution."
            )

        if str(trial.get("sync_manual_override", "")).lower() == "true":
            st.info("Manual synchronisation override was applied.")

    st.caption("Prototype — MSc Design Engineering | Sensing and IoT")


    # --------------------------------------------------
    # 9. Visual stroke review
    # --------------------------------------------------

    st.divider()
    st.header("Visual stroke review")

    trial_dir = BASE_DIR / "trials" / selected_trial

    video_tab, graph_tab, sync_tab = st.tabs([
        "Video replay",
        "Stroke analysis",
        "Synchronisation"
    ])

    with video_tab:
        video_path = trial_dir / "ball_tracking_preview.mp4"

        if video_path.exists():
            st.video(str(video_path))
            st.caption("Recorded putt with computer vision ball tracking.")
        else:
            st.info("No tracking video available for this trial.")

    with graph_tab:
        graph_path = trial_dir / "pipeline_stroke.png"

        if graph_path.exists():
            st.image(str(graph_path), width="stretch")
            st.caption(
                "Stroke phases identified from synchronised "
                "IMU and computer vision data."
            )
        else:
            st.info("No stroke segmentation graph available.")

    with sync_tab:
        sync_path = trial_dir / "pipeline_sync.png"

        if sync_path.exists():
            st.image(str(sync_path), width="stretch")
            st.caption("Temporal alignment of the two sensing sources.")
        else:
            st.info("No synchronisation graph available.")


    # --------------------------------------------------
    # 10. Interactive stroke replay
    # --------------------------------------------------

    from stroke_replay import create_stroke_replay

    st.divider()
    st.header("Interactive stroke replay")

    st.caption(
        "Explore your recorded putter rotation "
        "and ball movement on a shared timeline."
    )

    try:

        replay_fig = create_stroke_replay(
            trial_dir,
            trial
        )

        st.plotly_chart(
            replay_fig,
            width="stretch"
        )

        st.caption(
            "The putter animation is a simplified rotational "
            "representation derived from gyroscope readings. "
            "It does not reconstruct actual putterhead position "
            "or body posture. Ball coordinates are obtained "
            "from computer vision."
        )

    except Exception as e:

        st.warning(
            f"Stroke replay unavailable: {e}"
        )

elif page == 'Practice Studio':
    from practice_coach import show_practice_coach

    st.divider()

    show_practice_coach(trial)

elif page == 'My Progress':
    from progress_dashboard import show_progress_dashboard

    st.divider()

    show_progress_dashboard(df)

elif page == 'Distance Lab':
    from distance_prediction import show_distance_prediction

    st.divider()

    show_distance_prediction(
        BASE_DIR,
        selected_trial,
        target_distance
    )

elif page == 'About':
    st.title("About Birdie Studio")
    st.write("A personalised putting feedback prototype developed for MSc Design Engineering | Sensing and IoT.")
    st.write("Arduino IMU and camera recordings are processed in Python, synchronised and segmented into stroke phases before features are displayed in Streamlit.")
    st.info("The rotational replay is simplified, angular stroke balance is a proxy for spatial balance, and distance prediction is exploratory. The New Putt page supports assisted recording and post-stroke processing; continuous live sensing is not implemented.")

