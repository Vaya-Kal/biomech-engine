"""Sidebar: video selection, analysis settings, video preview, running the analysis, and analysis history."""

import base64
import json
import re
import shutil
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import streamlit as st

from settings import SUPPORTED_MOVEMENTS, BiomechanicsConfig, config
from ui.video import render_video_preview, video_duration

MOVEMENT_LABELS = {name: name.replace("_", " ").title() for name in SUPPORTED_MOVEMENTS}
MOVEMENT_LABELS["general"] = "General measurements"

# App logo: a runner with tracked joints on a coach's clipboard. st.html strips inline SVG, so it is an image.
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32">'
    '<rect x="5" y="4" width="22" height="26" rx="3" fill="#94a3b8"/>'
    '<rect x="7.5" y="7.5" width="17" height="20" rx="1.5" fill="#fff"/>'
    '<rect x="11" y="2" width="10" height="4.5" rx="1.5" fill="#0e9f8e"/>'
    '<path d="M17.5 12.5 L15.5 18 M17 14 L20.5 16 L22 14 M17 14 L13.5 15.5 L12 18 M15.5 18 L19 20 L18.5 24.5 '
    'M15.5 18 L13 21.5 L10 22" stroke="#1f2937" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    '<g fill="#0e9f8e"><circle cx="18.5" cy="10.5" r="1.8"/><circle cx="15.5" cy="18" r="1.1"/>'
    '<circle cx="19" cy="20" r="1.1"/><circle cx="13" cy="21.5" r="1.1"/></g></svg>'
)
LOGO = f'<img src="data:image/svg+xml;base64,{base64.b64encode(LOGO_SVG.encode()).decode()}" width="32" height="32" alt="">'
STEP = "<div class='sidebar-step'><span>{}</span>{}</div>"  # numbered step heading


def render_sidebar():
    """Render the sidebar steps and return the chosen video, its key, height and settings."""
    with st.sidebar:
        st.html(
            "<style>[data-testid='stSidebarUserContent'] { padding-top: 0 !important; padding-bottom: 0.5rem !important; }"
            ".sidebar-step{display:flex;align-items:center;gap:.5rem;font-weight:700;margin:.6rem 0 -.4rem}"
            ".sidebar-step span{display:grid;place-items:center;width:1.3rem;height:1.3rem;border-radius:50%;"
            "background:#0E9F8E;color:#fff;font-size:.75rem}</style>"
            f"<div style='display:flex;align-items:center;gap:0.4rem;font-size:1.5rem;font-weight:700;line-height:1.3'>{LOGO} Biomech Coach</div>"
        )
        st.html(STEP.format(1, "Video"))
        video, video_key = choose_video()
        history = st.session_state.get("analysis_history", {}).get(video_key, [])
        preview_slot = st.empty() if video is not None else None  # filled once the movement and interval are known

        st.html(STEP.format(2, "Movement"))
        controls = st.session_state.setdefault("video_controls", {})
        previous = controls.get(video_key, {})
        movement_column, height_column = st.columns(2)
        with movement_column:
            movement = st.selectbox(
                "Movement", options=list(MOVEMENT_LABELS),
                index=list(MOVEMENT_LABELS).index(previous.get("movement", config.biomechanics.movement)),
                format_func=lambda value: "General" if value == "general" else MOVEMENT_LABELS[value],
                help="Generic measurements use the full video. Select a movement to detect repetitions and phases.",
                key=f"movement_{video_key}",
            )
        with height_column:
            height = st.number_input("Height (m)", min_value=0.1, value=float(previous.get("height", config.person_height_m or 1.7)), key=f"height_{video_key}")
        interval_slot = st.empty() if video is not None else None
        if video_key is not None:
            controls[video_key] = {"height": height, "movement": movement}

        settings = replace(config.biomechanics, movement=movement, start_s=0.0, end_s=None)
        duration = None
        if video is not None:
            settings, duration = render_interval_and_preview(video, video_key, settings, history, preview_slot, interval_slot)
        st.html(STEP.format(3, "Analyze"))
        render_analyze_button(history, settings, duration)
    return video, video_key, height, settings


def choose_video():
    """Collect uploaded and previously analyzed videos and return the selected one with its key."""
    videos = st.session_state.setdefault("session_videos", {})
    # Restore videos from analyses saved earlier in this session.
    for key, history in st.session_state.get("analysis_history", {}).items():
        if key in videos or not history:
            continue
        source_path = next(Path(history[0]["pose_path"]).parent.glob("source.*"), None)
        if source_path is not None and source_path.is_file():
            saved = BytesIO(source_path.read_bytes())
            saved.name = f"{source_path.parent.name}{source_path.suffix}"
            videos[key] = saved

    # Select a new upload once, without overriding later choices in the list.
    uploaded = st.file_uploader("Add a video", type=["mp4", "mov"], label_visibility="collapsed")
    uploaded_key = sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
    if uploaded is not None:
        videos[uploaded_key] = uploaded
        if st.session_state.get("last_uploaded_video") != uploaded_key:
            st.session_state["selected_video_key"] = uploaded_key
    st.session_state["last_uploaded_video"] = uploaded_key
    if not videos:
        return None, None
    if st.session_state.get("selected_video_key") not in videos:
        st.session_state["selected_video_key"] = next(reversed(videos))
    if len(videos) == 1:
        video_key = next(iter(videos))
    else:
        video_key = st.selectbox(
            "Recent videos", list(reversed(videos)),
            format_func=lambda key: videos[key].name, key="selected_video_key",
        )
    return videos[video_key], video_key


def render_interval_and_preview(video, video_key: str, settings: BiomechanicsConfig, history: list, preview_slot, interval_slot):
    """Fill the interval slider and video preview; return the settings and the duration, or None if invalid."""
    suffix = Path(video.name).suffix.lower()
    try:
        duration = video_duration(video.getvalue(), suffix)
        seek = 0.0
        if settings.movement != "general":
            start = min(config.biomechanics.start_s, duration)
            end = min(config.biomechanics.end_s, duration) if config.biomechanics.end_s is not None else duration
            preview_key = f"preview_interval_{video_key}"
            previous_start, previous_end, seek = st.session_state.get(preview_key, (start, end, start))
            with interval_slot.container():
                start, end = st.slider("Interval (s)", 0.0, duration, (previous_start, previous_end), step=0.01, key=f"movement_interval_{video_key}")

            # Seek the preview to the boundary that changed and keep it on later reruns.
            if start != previous_start:
                seek = start
            elif end != previous_end:
                seek = end
            st.session_state[preview_key] = (start, end, seek)
            # The slider moves in 0.01 s steps, so an end within one step of the video's end means the end.
            settings = replace(settings, start_s=start, end_s=None if end >= duration - 0.01 else end)

        # Overlay the pose of the analysis selected in the history, if its file still exists.
        with preview_slot.container():
            selected = st.session_state.get(f"analysis_history_{video_key}", len(history) - 1)
            analysis = history[selected] if 0 <= selected < len(history) else None
            pose_path = analysis["pose_path"] if analysis else None
            if pose_path and not Path(pose_path).is_file():
                pose_path = None
            threshold = analysis["report"]["quality"]["landmark_score_threshold"] if pose_path else 0.0
            render_video_preview(video.getvalue(), suffix, seek, pose_path, threshold)
        settings.validate(duration)
        return settings, duration
    except (OSError, ValueError) as error:
        st.error(str(error))
        return settings, None


def render_analyze_button(history: list, settings: BiomechanicsConfig, duration: float | None) -> None:
    """Show the analyze button, disabled while invalid, running, or when this selection already has a run."""
    valid = duration is not None
    processing = st.session_state.get("analysis_in_progress", False)

    # Times match within half a slider step; an end of None means the end of the video.
    def same_time(first, second):
        if not valid or first is None and second is None:
            return first == second
        first, second = (duration if value is None else value for value in (first, second))
        return abs(first - second) < 0.005

    analyzed = any(
        selection["movement"] == settings.movement
        and same_time(selection["start_s"], settings.start_s)
        and same_time(selection["end_s"], settings.end_s)
        for selection in (run["report"]["analysis_selection"] for run in history)
    )
    st.button(
        "Analyze video", type="primary", use_container_width=True,
        disabled=not valid or processing or analyzed,
        help="Already analyzed: see Past runs." if analyzed and not processing else None,
        on_click=st.session_state.__setitem__, args=("analysis_in_progress", True),
    )
    if not processing and st.session_state.get("analysis_error"):
        st.error(st.session_state["analysis_error"])


def save_analysis(video_key: str, analysis: dict) -> None:
    """Append a completed run to the video's history and select it."""
    history = st.session_state.setdefault("analysis_history", {}).setdefault(video_key, [])
    history.append(analysis)
    selected = len(history) - 1
    st.session_state.setdefault("history_selection", {})[video_key] = selected
    st.session_state[f"analysis_history_{video_key}"] = selected


def select_analysis(video_key: str | None) -> dict | None:
    """Show the history selector for this video and return the selected run."""
    history = st.session_state.get("analysis_history", {}).get(video_key, []) if video_key is not None else []
    if not history:
        return None
    selections = st.session_state.setdefault("history_selection", {})
    selector_key = f"analysis_history_{video_key}"

    # Label each run by its movement and analyzed interval.
    labels = []
    for index, analysis in enumerate(history):
        selection = analysis["report"]["analysis_selection"]
        end = f"{selection['end_s']:.2f} s" if selection["end_s"] is not None else "end"
        labels.append(f"{MOVEMENT_LABELS[selection['movement']]} · {selection['start_s']:.2f} s–{end} · Run {index + 1}")

    # Restore the last selection when returning to a previously uploaded video.
    if selector_key not in st.session_state:
        st.session_state[selector_key] = selections.get(video_key, 0)
    selected = st.sidebar.selectbox("Past runs", options=list(range(len(history))), format_func=lambda index: labels[index], key=selector_key)
    selections[video_key] = selected
    return history[selected]


def run_video_analysis(video, height: float, settings: BiomechanicsConfig) -> dict:
    """Copy the upload into a new output folder, run the pipeline, and return a new analysis history entry."""
    with st.spinner("Analyzing video with ViTPose and WHAM. This may take a while..."):
        suffix = Path(video.name).suffix.lower()
        if suffix not in {".mp4", ".mov"}:
            raise ValueError("Upload an MP4 or MOV video")
        if height <= 0:
            raise ValueError("Person height must be greater than zero meters")
        video_name = re.sub(r"[^\w-]+", "_", Path(video.name).stem).strip("_") or "video"
        output_dir = config.project_root / "data" / "outputs" / f"{video_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        output_dir.mkdir(parents=True)
        input_path = output_dir / f"source{suffix}"
        video.seek(0)
        with input_path.open("wb") as destination:
            shutil.copyfileobj(video, destination)

        # Imported here so the page loads without torch and the pose models.
        from biomech_engine.pipeline import run_pipeline

        report_path = run_pipeline(input_path, output_dir, person_height_m=height, biomechanics=settings)["biomechanics"]
        pose_path = report_path.with_name("pose.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        pose = json.loads(pose_path.read_text(encoding="utf-8"))
    return {
        "report": report,
        "pose_metadata": {key: pose[key] for key in ("source", "processing", "detected_frame_count")},
        "pose_path": str(pose_path),
        "coaching_notes": None,
        "messages": [],
    }
