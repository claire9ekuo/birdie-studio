
import streamlit as st
import numpy as np
import plotly.graph_objects as go


# --------------------------------------------------
# 1. Animated tempo trainer
# --------------------------------------------------

def tempo_animation(back, forward):

    total = back + forward
    ref_back = total * 2 / 3
    ref_forward = total / 3

    times = np.linspace(
        0, total, max(2, int(total * 30))
    )

    def angle_at(t, b, f):

        if t <= b:
            return -15 * (
                1 - np.cos(np.pi * t / b)
            ) / 2

        progress = min(1, (t - b) / f)

        return -15 * (
            1 + np.cos(np.pi * progress)
        ) / 2

    def putter(angle, centre, colour, name):

        rad = np.radians(angle)

        x = centre + 80 * np.sin(rad)
        y = -80 * np.cos(rad)

        hx = 7 * np.cos(rad)
        hy = 7 * np.sin(rad)

        return go.Scatter(
            x=[
                centre, x, None,
                x - hx, x + hx
            ],
            y=[
                0, y, None,
                y - hy, y + hy
            ],
            mode="lines",
            line=dict(
                color=colour,
                width=6
            ),
            name=name
        )

    def get_traces(t):

        return [
            putter(
                angle_at(t, back, forward),
                -50,
                "#6487B8",
                "Your timing"
            ),
            putter(
                angle_at(t, ref_back, ref_forward),
                50,
                "#55A58A",
                "Reference timing"
            )
        ]

    fig = go.Figure(
        data=get_traces(0)
    )

    frames = []

    for i, t in enumerate(times):

        actual_phase = (
            "Backswing" if t < back
            else "Forward"
        )

        ref_phase = (
            "Backswing" if t < ref_back
            else "Forward"
        )

        frames.append(
            go.Frame(
                name=str(i),
                data=get_traces(t),
                traces=[0, 1],
                layout=go.Layout(
                    title_text=(
                        f"Your stroke: {actual_phase}"
                        f" | Reference: {ref_phase}"
                    )
                )
            )
        )

    fig.frames = frames

    fig.add_annotation(
        x=-50, y=12,
        text="Your timing",
        showarrow=False
    )

    fig.add_annotation(
        x=50, y=12,
        text="2:1 reference",
        showarrow=False
    )

    for centre in [-50, 50]:

        fig.add_shape(
            type="line",
            x0=centre,
            y0=0,
            x1=centre,
            y1=-80,
            line=dict(
                color="#94A3B8",
                dash="dash"
            )
        )

    fig.update_layout(
        title="Compare your rhythm",
        height=400,
        showlegend=False,

        xaxis=dict(
            range=[-110, 110],
            visible=False
        ),

        yaxis=dict(
            range=[-100, 25],
            visible=False,
            scaleanchor="x",
            scaleratio=1
        ),

        margin=dict(
            l=10, r=10,
            t=70, b=80
        ),

        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.35,
                y=-0.1,
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(
                                    duration=33,
                                    redraw=True
                                ),
                                transition=dict(
                                    duration=0
                                ),
                                fromcurrent=True
                            )
                        ]
                    ),
                    dict(
                        label="Pause",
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
        ]
    )

    return fig


# --------------------------------------------------
# 2. Stroke balance comparison
# --------------------------------------------------

def balance_figure(back_angle, follow_angle):

    total = back_angle + follow_angle

    ref_back = total * 0.6
    ref_follow = total * 0.4

    fig = go.Figure()

    def add_putter(angle, colour, name, dash):

        rad = np.radians(angle)

        x = 80 * np.sin(rad)
        y = -80 * np.cos(rad)

        fig.add_trace(
            go.Scatter(
                x=[0, x],
                y=[0, y],
                mode="lines+markers",
                line=dict(
                    color=colour,
                    width=3,
                    dash=dash
                ),
                marker=dict(size=[5, 9]),
                name=name
            )
        )

    add_putter(
        -back_angle,
        "#6487B8",
        "Your backswing",
        "solid"
    )

    add_putter(
        follow_angle,
        "#6487B8",
        "Your follow-through",
        "solid"
    )

    add_putter(
        -ref_back,
        "#55A58A",
        "Reference backswing",
        "dash"
    )

    add_putter(
        ref_follow,
        "#55A58A",
        "Reference follow-through",
        "dash"
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=0,
        y1=-80,
        line=dict(
            color="#94A3B8",
            dash="dot"
        )
    )

    fig.update_layout(
        height=400,
        xaxis=dict(
            visible=False,
            range=[-85, 85]
        ),
        yaxis=dict(
            visible=False,
            range=[-95, 15],
            scaleanchor="x",
            scaleratio=1
        ),
        legend=dict(
            orientation="h",
            y=-0.1
        ),
        margin=dict(
            l=10, r=10,
            t=20, b=60
        )
    )

    return fig


# --------------------------------------------------
# 3. Streamlit coaching interface
# --------------------------------------------------

def show_practice_coach(trial):

    st.header("Practice coach")

    st.caption(
        "Explore suggested adjustments based "
        "on your recorded stroke."
    )

    tempo_tab, balance_tab = st.tabs([
        "Rhythm trainer",
        "Stroke balance"
    ])

    # ------------------------------------------
    # Tempo coaching
    # ------------------------------------------

    with tempo_tab:

        back = float(trial["backswing_duration_s"])
        forward = float(trial["forward_duration_s"])

        if back <= 0 or forward <= 0:
            st.warning("Invalid stroke timing.")
        else:

            tempo = back / forward
            total = back + forward

            ref_back = total * 2 / 3
            ref_forward = total / 3

            col1, col2 = st.columns(2)

            col1.metric(
                "Your tempo",
                f"{tempo:.2f} : 1"
            )

            col2.metric(
                "Practice reference",
                "2.00 : 1"
            )

            st.plotly_chart(
                tempo_animation(back, forward),
                width="stretch"
            )

            st.table({
                "Phase": [
                    "Backswing",
                    "Forward"
                ],
                "Your timing": [
                    f"{back:.2f} s",
                    f"{forward:.2f} s"
                ],
                "Practice timing": [
                    f"{ref_back:.2f} s",
                    f"{ref_forward:.2f} s"
                ]
            })

            if tempo < 1.8:

                st.info(
                    "Try allowing slightly more time "
                    "for your backswing relative to "
                    "your forward swing."
                )

            elif tempo > 2.2:

                st.info(
                    "Try reducing the relative duration "
                    "of your backswing."
                )

            else:

                st.success(
                    "Your tempo is close to the reference. "
                    "Focus on reproducing this rhythm."
                )

            st.caption(
                "Both animations use the same illustrative "
                "angular movement to isolate differences "
                "in timing. They are not actual stroke replays."
            )

    # ------------------------------------------
    # Stroke balance coaching
    # ------------------------------------------

    with balance_tab:

        back_angle = float(
            trial["backswing_axis_excursion_deg"]
        )

        follow_angle = float(
            trial["follow_through_axis_excursion_deg"]
        )

        total = back_angle + follow_angle

        if total <= 0:

            st.warning("Invalid angular excursion.")

        else:

            back_pct = back_angle / total * 100

            col1, col2 = st.columns(2)

            col1.metric(
                "Your stroke balance",
                f"{back_pct:.0f} : {100-back_pct:.0f}"
            )

            col2.metric(
                "Practice reference",
                "60 : 40"
            )

            st.plotly_chart(
                balance_figure(
                    back_angle,
                    follow_angle
                ),
                width="stretch"
            )

            st.table({
                "Phase": [
                    "Backswing",
                    "Follow-through"
                ],
                "Your excursion": [
                    f"{back_angle:.1f} degrees",
                    f"{follow_angle:.1f} degrees"
                ],
                "Practice reference": [
                    f"{total * 0.6:.1f} degrees",
                    f"{total * 0.4:.1f} degrees"
                ]
            })

            if back_pct < 55:

                st.info(
                    "Experiment with a slightly larger "
                    "backswing relative to your follow-through."
                )

            elif back_pct > 65:

                st.info(
                    "Experiment with a slightly larger "
                    "follow-through relative to your backswing."
                )

            else:

                st.success(
                    "Your angular stroke balance is close "
                    "to the practice reference."
                )

            st.caption(
                "The reference redistributes your combined "
                "angular excursion into a 60:40 ratio. "
                "This is an illustrative training guide, "
                "not a validated optimal putter trajectory."
            )
