"""Streamlit entry point: page layout for session-based biomechanics analysis."""

import json
from html import escape

import streamlit as st

from settings import APP_VERSION, config
from ui import results
from ui.coaching import render_chat, render_coaching_analysis, render_research_status
from ui.sidebar import render_sidebar, run_video_analysis, save_analysis, select_analysis


def render_report_header(report: dict) -> None:
    """Show the title with the report download, the analyzed selection as chips, and input-quality issues."""
    selection = report["analysis_selection"]
    movement_types = report["definitions"]["movement_types"]
    if selection["movement"] == "general":
        title = "General measurements"
    else:
        # Name the page after the detected movement type when there is one.
        movement_type = report["movements"][0]["type"] if report["movements"] else None
        title = f"{(movement_types[movement_type]['name'] if movement_type else selection['movement']).title()} analysis"
    title_column, download_column = st.columns([5, 1], vertical_alignment="center")
    title_column.title(title)
    download_column.download_button(
        "Download report", data=json.dumps(report, indent=2), file_name="biomechanics.json",
        mime="application/json", icon=":material/download:", type="primary", width="stretch",
        help="All measurements as a JSON file",
    )

    # Describe the saved selection rather than the current sidebar values.
    chips = []
    if report["movements"]:
        name = movement_types[report["movements"][0]["type"]]["name"]
        count = len(report["movements"])
        chips.append(f"{count} {name}{'' if count == 1 else 's'}")
    if selection["movement"] != "general":
        end = f"{selection['end_s']:.2f} s" if selection["end_s"] is not None else "end"
        chips.append(f"{selection['start_s']:.2f} s–{end}")
    chips.append("Single camera · estimates")
    st.html(
        "<style>.run-chips{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:-.8rem}.run-chips span{background:#E8EEF5;"
        "border-radius:99px;padding:.15rem .7rem;font-size:.85rem;color:#475569}</style>"
        f"<div class='run-chips'>{''.join(f'<span>{escape(chip)}</span>' for chip in chips)}</div>"
    )
    if selection["movement"] == "general":
        st.info("General measurements only; movement detection was not requested.")
    elif selection["status"] == "no_matching_movement":
        st.info(f"No {selection['movement']} repetitions detected in this interval. Generic measurements are still available.")

    # Warn about input-quality problems without showing a misleading accuracy score.
    quality = report["quality"]
    if quality["overall"] is None:
        st.warning("Landmark scores are unavailable, so input quality cannot be checked.")
    elif quality["low_landmark_score_fraction"] > 0:
        st.warning("Some body landmarks have low detection scores. Review the results carefully; affected measurements may be unreliable.")
    if quality["missing_frame_count"] >= 5:
        repaired = report["processing"]["detection_interpolation"]["frame_indices"]
        detail = f" {len(repaired)} short-gap frames were interpolated for movement detection; affected repetitions need review." if repaired else " Movements in these gaps may have been missed or split."
        st.warning(f"Pose detection is missing in {quality['missing_frame_count']} video frames.{detail}")
    # Unfinished attempts, grouped by movement type, with the reason the type gives.
    incomplete = {}
    for attempt in quality["incomplete_movements"]:
        incomplete.setdefault(attempt["type"], []).append(attempt)
    for movement_type, attempts in incomplete.items():
        described = report["definitions"]["movement_types"][movement_type]
        times = ", ".join(f"{attempt['time_seconds']:.2f} s" for attempt in attempts)
        single = len(attempts) == 1
        label = f"Possible {described['name']}" + ("" if single else "s")
        excluded = "it was" if single else "they were"
        st.warning(f"{label} near {times}: {described['incomplete']}, so {excluded} excluded.")

    # Name individual repetitions with poor or incomplete landmark inputs.
    for movement in report["movements"]:
        input_quality = movement["input_quality"]
        if input_quality["status"] != "review":
            continue
        problems = []
        if input_quality["low_score_landmarks"]:
            problems.append(f"Low landmark scores: {', '.join(name.replace('_', ' ') for name in input_quality['low_score_landmarks'])}.")
        if input_quality["missing_score_landmarks"]:
            problems.append(f"Missing landmark scores: {', '.join(name.replace('_', ' ') for name in input_quality['missing_score_landmarks'])}.")
        if input_quality["missing_pose_frame_count"] >= 5:
            problems.append(f"Missing pose frames: {input_quality['missing_pose_frame_count']}.")
        if problems:
            st.warning(f"{movement['label']}: {' '.join(problems)} Its timing and measurements may be unreliable.")


def render_measurements(report: dict) -> None:
    """Show per-repetition comparison tables, or whole-video summaries when there are no repetitions."""
    if not report["movements"]:
        st.caption("Values cover the whole video. Range is the difference between the maximum and minimum.")
        for group, table in results.summary_tables(report).items():
            with st.expander(group, expanded=group == "Joint angles"):
                st.markdown(table, unsafe_allow_html=True)
        return
    for title, sections in results.movement_tables(report).items():
        st.subheader(f"{title} measurements")
        for label, table in sections.items():
            with st.expander(label, expanded=label == "Overall measurements"):
                st.markdown(table, unsafe_allow_html=True)


# Tabs as pills in the accent colour.
TAB_STYLE = (
    "<style>.stTabs [role='tablist']{gap:.4rem;border:none;box-shadow:none}"
    ".stTabs [data-testid='stTab']{background:#E8EEF5;border:none;border-radius:99px;padding:.3rem 1rem;height:auto}"
    ".stTabs [data-testid='stTab']::before,.stTabs [data-testid='stTab']::after{display:none}"
    ".stTabs [data-testid='stTab'][aria-selected='true']{background:#0E9F8E}"
    ".stTabs [data-testid='stTab'][aria-selected='true'] p{color:#fff}</style>"
)


# A fragment so switching tabs and chart controls does not reload the sidebar preview.
@st.fragment
def render_analysis_tabs(analysis: dict, model: str, video_key: str, movement: str) -> None:
    report = analysis["report"]
    tab_key = f"analysis_tabs_{video_key}_{movement}"
    has_repetitions = bool(report["movements"])
    measurement_tab = f"Per {movement.replace('_', ' ')}" if has_repetitions else "Measurements"
    st.html(TAB_STYLE)
    overview, measurements, charts = st.tabs(["Overview", measurement_tab, "Charts"], key=tab_key, on_change="rerun")
    with overview:
        if has_repetitions:
            results.render_highlights(report)
        st.button(
            "See all measurements →", type="tertiary",
            on_click=st.session_state.__setitem__, args=(tab_key, measurement_tab),
        )
        if has_repetitions:
            with st.container(width=1100):
                render_coaching_analysis(analysis, model)
                research_slot = st.container()
    with measurements:
        render_measurements(report)
        if has_repetitions:
            results.render_key_moments(analysis)
    with charts:
        if has_repetitions:
            results.render_timeline(report)
        results.render_side_chart(report)
        results.render_repetition_chart(report)
    # Fill the research slot last, after every tab has rendered.
    if has_repetitions and "research_job" in analysis:
        with research_slot:
            render_research_status(analysis)


def main():
    st.set_page_config(page_title="Biomech Coach", layout="wide", initial_sidebar_state=280)
    model = config.agent_model

    # Run the pipeline only after the analyze button set the flag, then rerun to show the result.
    video, video_key, height, settings = render_sidebar()
    if st.session_state.get("analysis_in_progress"):
        st.session_state.pop("analysis_error", None)
        try:
            save_analysis(video_key, run_video_analysis(video, height, settings))
        except Exception as error:
            st.session_state["analysis_error"] = f"Video analysis failed: {error}"
        finally:
            st.session_state.pop("analysis_in_progress", None)
        st.rerun()

    analysis = select_analysis(video_key)
    st.sidebar.html(
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-top:.6rem;padding-top:.6rem;"
        "border-top:1px solid #334155;font-size:.75rem;color:#94A3B8'>"
        "<span><span style='background:#0E9F8E33;color:#5EEAD4;border-radius:99px;padding:.1rem .5rem;margin-right:.35rem'>"
        f"● local</span>{escape(model)}</span><span>v{escape(APP_VERSION)}</span></div>"
    )
    if analysis is None:
        st.title("Analyze your movement")
        st.caption("Measurements, coaching notes and research from a single video.")
        st.info("Select Analyze video to create an analysis for this video." if video is not None else "Add a video in the sidebar to begin.")
        st.stop()

    report = analysis["report"]
    movement = report["analysis_selection"]["movement"]
    render_report_header(report)
    if movement == "general":
        render_measurements(report)
    else:
        render_analysis_tabs(analysis, model, video_key, movement)
    st.divider()
    render_chat(analysis, model)


main()
