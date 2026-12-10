import joblib
import numpy as np
import pandas as pd
import streamlit as st
from login import setup_auth
import json
import time
from streamlit_lottie import st_lottie
st.set_page_config(page_title="Exam Score Predictor", page_icon="📘", layout="wide")

st.title("📘 Estimate your exam score")
st.caption("Enter your usual week. The model estimates a score from your study time, attendance, sleep and lifestyle.")

authenticator=setup_auth()

auth_status=st.session_state.get("authentication_status")

if auth_status is False:
    st.sidebar.error("Incorrect Password/Username")

elif auth_status is None:
    st.sidebar.info("Enter Ur Login Details below")
    st.stop()
elif auth_status:

    with open("STUDENT.json",'r') as animation:
            lottie_data=json.load(animation)
    st_lottie(lottie_data, loop=False, height=200, key="run_5_sec")


    authenticator.logout("Sign Out","sidebar")

    with st.sidebar:
        st.success(f"Logged in  as {st.session_state["name"]}")
        st.divider()

    model = joblib.load("LinearRegressionModel.plk")

    authenticator=setup_auth


    predict_tab, whatif_tab, compare_tab, goal_tab = st.tabs(
        ["Predict", "What-if explorer", "Compare", "Goal planner"]
    )


    def predict_one(features):
        """Predicted score (0-100) for one list of 7 inputs, in model order."""
        return float(max(0, min(100, model.predict(np.array([features], dtype=float))[0])))


    def show_result(result):
        if not result:
            st.info("Fill in your habits and select **Predict score** to see your estimate.")
            return
        if "error" in result:
            st.error(result["error"])
            return

        score = result["score"]
        st.metric("Predicted exam score", f"{score:.1f} / 100")
        st.progress(int(score))

        if score >= 85:
            st.success("**Excellent.** Strong habits across the board. Keep this routine going.")
        elif score >= 70:
            st.info("**Good.** A solid result with room to improve in a few areas.")
        elif score >= 50:
            st.warning("**Average.** You're passing, but small changes could lift this noticeably.")
        else:
            st.error("**Needs attention.** Several factors are pulling this down.")

        if result["tips"]:
            with st.container(border=True):
                st.markdown("**Ways to improve**")
                for tip in result["tips"]:
                    st.markdown(f"- {tip}")


    with predict_tab:
        left, right = st.columns([3, 2], gap="large")

        with left, st.container(border=True):
            st.subheader("Study habits")
            c1, c2 = st.columns(2)
            study_hours = c1.slider("Study hours per day", 0.0, 15.0, 4.0, 0.5)
            attendance = c2.slider("Attendance (%)", 0, 100, 85)

            st.subheader("Daily routine")
            c1, c2 = st.columns(2)
            sleep_hours = c1.slider("Sleep hours per day", 0.0, 15.0, 7.0, 0.5)
            exercise_frequency = c2.slider("Exercise days per week", 0, 7, 3)
            c1, c2 = st.columns(2)
            part_time_job = c1.selectbox("Part-time job", ["No", "Yes"])
            extracurricular = c2.selectbox("Extracurricular activities", ["No", "Yes"])

            st.subheader("Wellbeing")
            mental_health = st.slider("Mental health rating (0 low, 10 excellent)", 0.0, 10.0, 6.0, 0.5)

            part_time_job_value = 1 if part_time_job == "Yes" else 0
            extracurricular_value = 1 if extracurricular == "Yes" else 0
            predict = st.button("Predict score", type="primary", use_container_width=True)

        if predict:
            try:
                input_data = np.array(
                    [[
                        study_hours,
                        attendance,
                        sleep_hours,
                        part_time_job_value,
                        extracurricular_value,
                        exercise_frequency,
                        mental_health,
                    ]],
                    dtype=float,
                )
                prediction = model.predict(input_data)[0]
                score = max(0, min(100, prediction))
                tips = [
                    text
                    for needed, text in [
                        (study_hours < 3, "Try adding an hour of focused study per day."),
                        (attendance < 80, "Attending more classes is one of the easiest gains."),
                        (sleep_hours < 6, "Aim for 7 or more hours of sleep."),
                        (mental_health < 5, "Consider talking to a friend, mentor or counsellor about how you're feeling."),
                    ]
                    if needed
                ]
                st.session_state.result = {"score": float(score), "tips": tips}
                st.session_state.setdefault("history", []).append(
                    {
                        "Study hours": study_hours,
                        "Attendance": attendance,
                        "Sleep hours": sleep_hours,
                        "Exercise days": exercise_frequency,
                        "Mental health": mental_health,
                        "Predicted score": round(float(score), 1),
                    }
                )
            except Exception as exc:
                st.session_state.result = {"error": f"Prediction failed: {exc}"}

        with right:
            with st.container(border=True):
                st.subheader("Your result")
                show_result(st.session_state.get("result"))

            if st.session_state.get("history"):
                with st.expander(f"Past predictions ({len(st.session_state.history)})"):
                    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)
                    if st.button("Clear history"):
                        st.session_state.history = []
                        st.rerun()


    FACTORS = { 
        "Study hours per day": (0, 0.0, 15.0),
        "Attendance (%)": (1, 0.0, 100.0),
        "Sleep hours per day": (2, 0.0, 15.0),
        "Exercise days per week": (5, 0.0, 7.0),
        "Mental health rating": (6, 0.0, 10.0),
    }

    with whatif_tab:
        st.subheader("See how one habit changes your score")
        st.caption("Everything else stays at the values you set in the Predict tab.")

        factor = st.selectbox("Habit to change", list(FACTORS))
        position, low, high = FACTORS[factor]

        base = [study_hours, attendance, sleep_hours, part_time_job_value,
                extracurricular_value, exercise_frequency, mental_health]
        values = np.linspace(low, high, 40)
        rows = np.tile(np.array(base, dtype=float), (len(values), 1))
        rows[:, position] = values

        try:
            scores = np.clip(model.predict(rows), 0, 100)
            chart = pd.DataFrame({factor: values, "Predicted score": scores}).set_index(factor)
            st.line_chart(chart, y_label="Predicted score")

            best = int(np.argmax(scores))
            worst = int(np.argmin(scores))
            c1, c2 = st.columns(2)
            c1.metric(f"Best {factor.lower()}", f"{values[best]:.1f}", f"{scores[best]:.1f} score")
            c2.metric(f"Worst {factor.lower()}", f"{values[worst]:.1f}", f"{scores[worst]:.1f} score", delta_color="inverse")
        except Exception as exc:
            st.error(f"Chart failed: {exc}")


    def scenario(title, key, d):
        with st.container(border=True):
            st.subheader(title)
            study = st.slider("Study hours per day", 0.0, 15.0, d[0], 0.5, key=f"{key}_study")
            att = st.slider("Attendance (%)", 0, 100, d[1], key=f"{key}_att")
            sleep = st.slider("Sleep hours per day", 0.0, 15.0, d[2], 0.5, key=f"{key}_sleep")
            exercise = st.slider("Exercise days per week", 0, 7, d[5], key=f"{key}_ex")
            mental = st.slider("Mental health rating", 0.0, 10.0, d[6], 0.5, key=f"{key}_mental")
            c1, c2 = st.columns(2)
            job = c1.selectbox("Part-time job", ["No", "Yes"], index=d[3], key=f"{key}_job")
            extra = c2.selectbox("Extracurriculars", ["No", "Yes"], index=d[4], key=f"{key}_extra")
        return [study, att, sleep, int(job == "Yes"), int(extra == "Yes"), exercise, mental]


    with compare_tab:
        st.subheader("Compare two routines side by side")
        st.caption("Set up two different weeks and see which one scores higher.")

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            a = scenario("Routine A", "a", (3.0, 75, 6.0, 0, 0, 2, 5.0))
        with col_b:
            b = scenario("Routine B", "b", (6.0, 95, 8.0, 0, 1, 4, 7.0))

        try:
            score_a, score_b = predict_one(a), predict_one(b)
            m1, m2 = st.columns(2)
            m1.metric("Routine A", f"{score_a:.1f} / 100")
            m2.metric("Routine B", f"{score_b:.1f} / 100", f"{score_b - score_a:+.1f} vs A")
            st.bar_chart(pd.DataFrame({"Predicted score": [score_a, score_b]}, index=["Routine A", "Routine B"]))
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")


    with goal_tab:
        st.subheader("What would it take to reach your target?")
        st.caption("For each habit on its own, the smallest change from your Predict-tab values that reaches the target.")

        target = st.slider("Target exam score", 0, 100, 80)

        try:
            current_score = predict_one(base)
            if current_score >= target:
                st.success(f"Your current habits already predict {current_score:.1f}, which meets your target.")
            else:
                st.info(f"Your current habits predict {current_score:.1f}. You need {target - current_score:.1f} more points.")
                plan = []
                for name, (position, low, high) in FACTORS.items():
                    values = np.linspace(low, high, 151)
                    rows = np.tile(np.array(base, dtype=float), (len(values), 1))
                    rows[:, position] = values
                    scores = np.clip(model.predict(rows), 0, 100)
                    reachable = values[scores >= target]
                    current = base[position]
                    if len(reachable) == 0:
                        plan.append({"Habit": name, "Now": round(current, 1), "Needed": "Not enough alone", "Change": "-"})
                    else:
                        needed = reachable[np.argmin(np.abs(reachable - current))]
                        plan.append({"Habit": name, "Now": round(current, 1),
                                    "Needed": f"{needed:.1f}", "Change": f"{needed - current:+.1f}"})
                st.dataframe(pd.DataFrame(plan), hide_index=True, use_container_width=True)
                st.caption("Combining small changes in several habits is usually easier than one big change.")
        except Exception as exc:
            st.error(f"Planner failed: {exc}")