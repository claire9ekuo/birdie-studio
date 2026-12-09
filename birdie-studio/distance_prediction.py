
import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def show_distance_prediction(
    base_dir, selected_trial, target_distance
):

    st.header("Distance prediction")

    st.caption(
        "Explore how well putter motion can "
        "estimate ball displacement."
    )

    # ------------------------------------------
    # 1. Locate existing prediction results
    # ------------------------------------------

    result_folders = sorted([
        p.parent
        for p in base_dir.rglob("model_comparison.csv")
        if ".venv" not in p.parts
        and (p.parent / "trial_predictions.csv").exists()
    ])

    if not result_folders:

        st.warning(
            "Prediction results not found. "
            "Run predict_distance.py first."
        )

        return

    if len(result_folders) > 1:

        result_dir = st.selectbox(
            "Select prediction dataset",
            result_folders,
            format_func=lambda p: str(
                p.relative_to(base_dir)
            )
        )

    else:

        result_dir = result_folders[0]

    results = pd.read_csv(
        result_dir / "model_comparison.csv"
    )

    predictions = pd.read_csv(
        result_dir / "trial_predictions.csv"
    )

    results = results.sort_values("MAE_video")

    best_model = results.iloc[0]["model"]

    # ------------------------------------------
    # 2. Model selection
    # ------------------------------------------

    models = results["model"].tolist()

    selected_model = st.selectbox(
        "Select prediction model",
        models
    )

    model_info = results[
        results["model"] == selected_model
    ].iloc[0]

    st.caption(
        f"Lowest cross-validation MAE: {best_model}"
    )

    # ------------------------------------------
    # 3. Individual trial prediction
    # ------------------------------------------

    row = predictions[
        predictions["trial"] == selected_trial
    ]

    if row.empty:

        st.info(
            "This trial was not included in "
            "the regression evaluation."
        )

    else:

        row = row.iloc[0]

        predicted = float(row[selected_model])
        measured = float(row["ball_distance_cm"])
        physical = float(row["Actual ball distance"])

        error = abs(predicted - measured)

        st.subheader(
            f"Distance comparison — {selected_trial}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted distance",
            f"{predicted:.1f} cm"
        )

        col2.metric(
            "Camera-measured distance",
            f"{measured:.1f} cm"
        )

        col3.metric(
            "Absolute prediction error",
            f"{error:.1f} cm"
        )

        # --------------------------------------
        # 4. Visual distance comparison
        # --------------------------------------

        fig = go.Figure()

        fig.add_vrect(
            x0=target_distance - 5,
            x1=target_distance + 5,
            fillcolor="#55A58A",
            opacity=0.15,
            line_width=0
        )

        fig.add_vline(
            x=target_distance,
            line_dash="dash",
            line_color="#55A58A",
            annotation_text="Practice target"
        )

        distances = [
            predicted,
            measured,
            physical
        ]

        labels = [
            "IMU prediction",
            "Camera measurement",
            "Physical measurement"
        ]

        colours = [
            "#6487B8",
            "#DCA04D",
            "#55A58A"
        ]

        for value, label, colour in zip(
            distances, labels, colours
        ):

            fig.add_trace(
                go.Scatter(
                    x=[value],
                    y=[label],
                    mode="markers+text",
                    marker=dict(
                        size=18,
                        color=colour
                    ),
                    text=[f"{value:.1f} cm"],
                    textposition="top center",
                    name=label
                )
            )

        fig.update_layout(
            height=300,
            showlegend=False,
            xaxis=dict(
                title="Distance (cm)",
                range=[
                    min(0, predicted - 10),
                    max(120, max(distances) + 15)
                ]
            ),
            margin=dict(
                l=10, r=20, t=50, b=40
            )
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        if predicted < 0:

            st.warning(
                "The regression produced a negative "
                "distance. This is physically invalid "
                "and illustrates a model limitation."
            )

        st.caption(
            "This is a held-out prediction. "
            "The selected trial was excluded "
            "from its model training data."
        )

    # ------------------------------------------
    # 5. Model performance
    # ------------------------------------------

    st.divider()
    st.subheader("How reliable is the prediction?")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean absolute error",
        f"{model_info['MAE_video']:.2f} cm"
    )

    col2.metric(
        "RMSE",
        f"{model_info['RMSE_video']:.2f} cm"
    )

    col3.metric(
        "R²",
        f"{model_info['R2_video']:.3f}"
    )

    baseline = results[
        results["model"] == "M0 baseline"
    ]

    if not baseline.empty:

        baseline_mae = float(
            baseline.iloc[0]["MAE_video"]
        )

        model_mae = float(
            model_info["MAE_video"]
        )

        if baseline_mae > 0:

            improvement = (
                (baseline_mae - model_mae)
                / baseline_mae * 100
            )

            if improvement > 0:

                st.success(
                    f"This model reduces MAE by "
                    f"{improvement:.1f}% compared "
                    "with the baseline."
                )

            elif improvement < 0:

                st.info(
                    "This model performs worse "
                    "than the baseline."
                )

            else:

                st.info(
                    "This model has the same MAE "
                    "as the baseline."
                )

    # ------------------------------------------
    # 6. Predicted vs measured scatter plot
    # ------------------------------------------

    st.subheader("Predicted vs measured distance")

    reference = st.radio(
        "Measurement reference",
        [
            "Camera measurement",
            "Physical measurement"
        ],
        horizontal=True
    )

    actual_col = (
        "ball_distance_cm"
        if reference == "Camera measurement"
        else "Actual ball distance"
    )

    actual = predictions[actual_col]
    estimated = predictions[selected_model]

    lo = min(actual.min(), estimated.min())
    hi = max(actual.max(), estimated.max())

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(
                color="gray",
                dash="dash"
            ),
            name="Perfect prediction"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=actual,
            y=estimated,
            mode="markers",
            text=predictions["trial"],
            marker=dict(
                size=10,
                color="#6487B8"
            ),
            name="Held-out predictions"
        )
    )

    fig.update_layout(
        height=450,
        xaxis_title="Measured distance (cm)",
        yaxis_title="Predicted distance (cm)"
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Points closer to the diagonal line "
        "represent more accurate predictions."
    )

    # ------------------------------------------
    # 7. Detailed model comparison
    # ------------------------------------------

    with st.expander("Compare all regression models"):

        st.dataframe(
            results.round(3),
            hide_index=True,
            width="stretch"
        )

        st.write(
            "Number of evaluated trials:",
            len(predictions)
        )

        st.caption(
            "Models were evaluated using "
            "leave-one-out cross-validation. "
            "Results are exploratory due to "
            "the limited sample size."
        )
