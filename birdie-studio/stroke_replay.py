
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def create_stroke_replay(trial_dir, trial):

    # ------------------------------------------
    # 1. Load recorded data
    # ------------------------------------------

    imu = pd.read_csv(trial_dir / "imu.csv")
    ball = pd.read_csv(trial_dir / "ball.csv")

    start = float(trial["stroke_start_s"])
    transition = float(trial["transition_s"])
    impact = float(trial["impact_s"])
    end = float(trial["stroke_end_s"])

    offset = float(trial["offset_s"])
    axis = trial["dominant_axis"]

    # ------------------------------------------
    # 2. Align IMU timestamps with video
    # ------------------------------------------

    imu["time_s"] = (
        imu["time_ms"] - imu["time_ms"].iloc[0]
    ) / 1000

    imu["aligned_time"] = imu["time_s"] - offset

    dt = np.median(np.diff(imu["aligned_time"]))

    smooth_samples = max(3, int(0.08 / dt))
    smooth_samples |= 1

    imu["gyro_smooth"] = (
        imu[axis]
        .rolling(
            smooth_samples,
            center=True,
            min_periods=1
        )
        .mean()
    )

    # ------------------------------------------
    # 3. Approximate angular displacement
    # ------------------------------------------

    stroke = imu[
        (imu["aligned_time"] >= start)
        & (imu["aligned_time"] <= end)
    ].copy()

    if len(stroke) < 2:
        raise ValueError("Insufficient stroke data.")

    t = stroke["aligned_time"].to_numpy()
    gyro = stroke["gyro_smooth"].to_numpy()

    # Trapezoidal integration
    angular_steps = (
        (gyro[1:] + gyro[:-1]) / 2
        * np.diff(t)
    )

    angles = np.concatenate([
        [0],
        np.cumsum(angular_steps)
    ])

    # Standardise the visual direction:
    # backswing left, forward swing right.

    back_mask = t <= transition

    if np.mean(gyro[back_mask]) > 0:
        angles = -angles

    # ------------------------------------------
    # 4. Prepare valid ball coordinates
    # ------------------------------------------

    valid = (
        ball["detected"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

    ball = ball[valid].dropna(
        subset=[
            "time_s",
            "x_cm",
            "y_cm",
            "distance_cm"
        ]
    ).sort_values("time_s")

    if ball.empty:
        raise ValueError("No valid ball coordinates.")

    bt = ball["time_s"].to_numpy()
    bx = ball["x_cm"].to_numpy()
    by = ball["y_cm"].to_numpy()
    bd = ball["distance_cm"].to_numpy()

    # Continue replay after the stroke ends
    # so the ball can finish rolling.

    replay_end = max(
        end,
        min(bt[-1], impact + 5)
    )

    frame_times = np.linspace(
        start,
        replay_end,
        max(2, int((replay_end - start) * 20))
    )

    # ------------------------------------------
    # 5. Prepare visual elements
    # ------------------------------------------

    shaft_length = 80

    def putter_geometry(angle):

        radians = np.radians(angle)

        x = shaft_length * np.sin(radians)
        y = -shaft_length * np.cos(radians)

        head_x = 7 * np.cos(radians)
        head_y = 7 * np.sin(radians)

        return (
            [0, x],
            [0, y],
            [x - head_x, x + head_x],
            [y - head_y, y + head_y]
        )

    def phase_at(time):

        if time < transition:
            return "Backswing", "#818CF8"

        elif time < impact:
            return "Forward swing", "#DCA04D"

        elif time <= end:
            return "Follow-through", "#55A58A"

        else:
            return "Ball rolling", "#64748B"

    def frame_data(time):

        angle = np.interp(time, t, angles)

        sx, sy, hx, hy = putter_geometry(angle)

        ball_x = np.interp(time, bt, bx)
        ball_y = np.interp(time, bt, by)

        travelled = np.interp(time, bt, bd)

        path_mask = (bt >= start) & (bt <= time)

        phase, colour = phase_at(time)

        return [
            go.Scatter(
                x=sx,
                y=sy,
                mode="lines",
                line=dict(
                    color=colour,
                    width=6
                ),
                name="Putter shaft"
            ),

            go.Scatter(
                x=hx,
                y=hy,
                mode="lines",
                line=dict(
                    color=colour,
                    width=12
                ),
                name="Putter head"
            ),

            go.Scatter(
                x=bx[path_mask],
                y=by[path_mask],
                mode="lines",
                line=dict(
                    color="#328B70",
                    width=2
                ),
                name="Ball trajectory"
            ),

            go.Scatter(
                x=[ball_x],
                y=[ball_y],
                mode="markers",
                marker=dict(
                    size=13,
                    color="white",
                    line=dict(
                        color="#64748B",
                        width=2
                    )
                ),
                name="Ball"
            )
        ], phase, travelled

    # ------------------------------------------
    # 6. Create the two-panel figure
    # ------------------------------------------

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Estimated putter rotation",
            "Recorded ball trajectory"
        ],
        horizontal_spacing=0.12
    )

    initial_data, _, _ = frame_data(start)

    for i, trace in enumerate(initial_data):

        fig.add_trace(
            trace,
            row=1,
            col=1 if i < 2 else 2
        )

    # Fixed pivot
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            marker=dict(
                size=9,
                color="#64748B"
            ),
            showlegend=False
        ),
        row=1,
        col=1
    )

    # Reference shaft position
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=0,
        y1=-80,
        line=dict(
            color="#94A3B8",
            dash="dash"
        ),
        row=1,
        col=1
    )

    # Experimental area
    fig.add_shape(
        type="rect",
        x0=0,
        y0=0,
        x1=60,
        y1=120,
        fillcolor="rgba(85,165,138,0.15)",
        line=dict(color="#55A58A"),
        layer="below",
        row=1,
        col=2
    )

    # ------------------------------------------
    # 7. Generate animation frames
    # ------------------------------------------

    frames = []

    for i, time in enumerate(frame_times):

        data, phase, travelled = frame_data(time)

        frames.append(
            go.Frame(
                name=str(i),
                data=data,
                traces=[0, 1, 2, 3],
                layout=go.Layout(
                    title_text=(
                        f"{phase} | "
                        f"{time - start:.2f} s | "
                        f"Ball displacement: "
                        f"{travelled:.1f} cm"
                    )
                )
            )
        )

    fig.frames = frames

    # ------------------------------------------
    # 8. Playback controls
    # ------------------------------------------

    slider_steps = []

    for i, time in enumerate(frame_times):

        slider_steps.append(
            dict(
                method="animate",
                args=[
                    [str(i)],
                    dict(
                        mode="immediate",
                        frame=dict(
                            duration=0,
                            redraw=True
                        ),
                        transition=dict(duration=0)
                    )
                ],
                label=f"{time - start:.1f}"
            )
        )

    fig.update_layout(
        title="Ready to replay",
        height=540,
        showlegend=False,
        margin=dict(
            l=20,
            r=20,
            t=90,
            b=110
        ),

        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0,
                y=-0.12,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(
                                    duration=50,
                                    redraw=True
                                ),
                                transition=dict(duration=0),
                                fromcurrent=True
                            )
                        ]
                    ),
                    dict(
                        label="Ⅱ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                mode="immediate",
                                frame=dict(duration=0),
                                transition=dict(duration=0)
                            )
                        ]
                    )
                ]
            )
        ],

        sliders=[
            dict(
                active=0,
                currentvalue=dict(
                    prefix="Time: ",
                    suffix=" s"
                ),
                steps=slider_steps,
                x=0.15,
                len=0.85,
                y=-0.12
            )
        ]
    )

    fig.update_xaxes(
        range=[-90, 90],
        visible=False,
        row=1,
        col=1
    )

    fig.update_yaxes(
        range=[-100, 15],
        visible=False,
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1
    )

    fig.update_xaxes(
        range=[-5, 65],
        title_text="Width (cm)",
        row=1,
        col=2
    )

    fig.update_yaxes(
        range=[-5, 125],
        title_text="Length (cm)",
        scaleanchor="x2",
        scaleratio=1,
        row=1,
        col=2
    )

    return fig
