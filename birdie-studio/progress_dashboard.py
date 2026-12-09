
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


def show_progress_dashboard(df):

    st.header("My putting progress")

    st.caption(
        "Explore your putting characteristics "
        "across recorded practice attempts."
    )

    data = df.copy()

    data = data.sort_values("trial")

    data = data.dropna(subset=[
        "tempo_ratio",
        "backswing_excursion_pct",
        "ball_distance_cm"
    ])

    if data.empty:
        st.warning("No valid trials available.")
        return

    # ------------------------------------------
    # 1. Summary metrics
    # ------------------------------------------

    average_tempo = data["tempo_ratio"].mean()

    average_balance = (
        data["backswing_excursion_pct"].mean()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Processed putts",
        len(data)
    )

    col2.metric(
        "Average tempo",
        f"{average_tempo:.2f} : 1"
    )

    col3.metric(
        "Average angular balance",
        f"{average_balance:.0f} : "
        f"{100-average_balance:.0f}"
    )

    # ------------------------------------------
    # 2. Select practice history
    # ------------------------------------------

    history = st.radio(
        "Practice history",
        ["All trials", "Last 5", "Last 10"],
        horizontal=True
    )

    if history == "Last 5":
        data = data.tail(5)

    elif history == "Last 10":
        data = data.tail(10)

    # ------------------------------------------
    # 3. Tempo consistency
    # ------------------------------------------

    st.subheader("Tempo consistency")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["trial"],
            y=data["tempo_ratio"],
            mode="lines+markers",
            name="Your tempo",
            line=dict(color="#6487B8")
        )
    )

    fig.add_hrect(
        y0=1.8,
        y1=2.2,
        fillcolor="#55A58A",
        opacity=0.15,
        line_width=0
    )

    fig.add_hline(
        y=2,
        line_dash="dash",
        line_color="#55A58A",
        annotation_text="2:1 reference"
    )

    fig.update_layout(
        height=330,
        xaxis_title="Putting trial",
        yaxis_title="Tempo ratio",
        showlegend=False
    )

    st.plotly_chart(fig, width="stretch")

    tempo_std = data["tempo_ratio"].std()

    tempo_close = (
        data["tempo_ratio"]
        .between(1.8, 2.2)
        .mean() * 100
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Tempo standard deviation",
        f"{tempo_std:.2f}"
    )

    col2.metric(
        "Putts within reference range",
        f"{tempo_close:.0f}%"
    )

    st.caption(
        "A lower standard deviation indicates "
        "more consistent stroke timing ratios."
    )

    # ------------------------------------------
    # 4. Angular stroke balance
    # ------------------------------------------

    st.subheader("Stroke balance consistency")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["trial"],
            y=data["backswing_excursion_pct"],
            mode="lines+markers",
            line=dict(color="#6487B8"),
            name="Backswing excursion"
        )
    )

    fig.add_hrect(
        y0=55,
        y1=65,
        fillcolor="#55A58A",
        opacity=0.15,
        line_width=0
    )

    fig.add_hline(
        y=60,
        line_dash="dash",
        line_color="#55A58A",
        annotation_text="60% reference"
    )

    fig.update_layout(
        height=330,
        xaxis_title="Putting trial",
        yaxis_title="Backswing excursion (%)",
        showlegend=False
    )

    st.plotly_chart(fig, width="stretch")

    balance_std = (
        data["backswing_excursion_pct"].std()
    )

    balance_close = (
        data["backswing_excursion_pct"]
        .between(55, 65)
        .mean() * 100
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Balance standard deviation",
        f"{balance_std:.1f} pp"
    )

    col2.metric(
        "Putts within reference range",
        f"{balance_close:.0f}%"
    )

    # ------------------------------------------
    # 5. Putting distance history
    # ------------------------------------------

    st.subheader("Putting distance history")

    fig = px.bar(
        data,
        x="trial",
        y="ball_distance_cm",
        labels={
            "trial": "Putting trial",
            "ball_distance_cm": "Ball displacement (cm)"
        },
        color_discrete_sequence=["#55A58A"]
    )

    fig.update_layout(height=330)

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Distance variation may reflect intentional "
        "changes in putting distance rather than "
        "inconsistent performance."
    )

    # ------------------------------------------
    # 6. Explore distance relationships
    # ------------------------------------------

    st.subheader("Understand your distance control")

    features = {
        "Pre-impact peak angular velocity":
            "preimpact_peak_gyro_deg_s",

        "Mean forward angular velocity":
            "mean_forward_gyro_deg_s",

        "Backswing angular excursion":
            "backswing_axis_excursion_deg",

        "Tempo ratio":
            "tempo_ratio",

        "Backswing excursion percentage":
            "backswing_excursion_pct",

        "Acceleration magnitude variation":
            "accel_variation_rms_g"
    }

    selected = st.selectbox(
        "Explore a stroke characteristic",
        list(features.keys())
    )

    feature = features[selected]

    valid = data.dropna(
        subset=[feature, "ball_distance_cm"]
    )

    if len(valid) >= 2:

        correlation = valid[feature].corr(
            valid["ball_distance_cm"]
        )

        fig = px.scatter(
            valid,
            x=feature,
            y="ball_distance_cm",
            hover_name="trial",
            labels={
                feature: selected,
                "ball_distance_cm":
                    "Ball displacement (cm)"
            },
            color_discrete_sequence=["#6487B8"]
        )

        fig.update_traces(marker=dict(size=10))

        fig.update_layout(height=380)

        st.plotly_chart(fig, width="stretch")

        if pd.notna(correlation):
            st.metric(
                "Pearson correlation (r)",
                f"{correlation:.2f}"
            )

        st.caption(
            "This relationship is based on your "
            "recorded trials. Correlation does not "
            "establish causation."
        )

    else:
        st.info("Insufficient data for comparison.")

