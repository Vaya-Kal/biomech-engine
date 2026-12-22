"""Coaching notes with background research, and the follow-up chat."""

import re
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import streamlit as st
import torch
from httpx import RequestError
from ollama import Client, ResponseError

from agent.coaching.follow_up import follow_up_answer
from agent.coaching.notes import coaching_notes
from agent.knowledge.retrieval import release_knowledge_gpu
from settings import config
from ui.results import highlighted_metrics

# Card labels matched against finding titles, so they work for any movement; the first card is the main finding.
FINDING_KINDS = (
    (r"\b(?:left|right|difference|asymmetry|symmetry)\b", "Left vs right"),
    (r"\b(?:at|during|after|before)\b", "Key moment"),
)
# A value with its unit in a measured sentence, shown in bold; repetition numbers such as "Jump 1" have no unit.
MEASURED_VALUE = re.compile(r"-?\d+(?:\.\d+)?(?:°|\s?(?:cm|ms|s|m)\b)")
FINDING_STYLE = (
    '<style>'
    '.finding-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:12px}'
    '.finding-card{border:1px solid #E2E8F0;border-radius:12px;background:white;padding:14px 16px;min-width:0}'
    '.finding-kind{font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#0E9F8E}'
    '.finding-card h4{margin:4px 0 10px;padding:0;font-size:1.05rem;color:#172033}'
    '.finding-measured{background:#F1F5F9;border-radius:8px;padding:8px 10px;color:#334155;line-height:1.5}'
    '.finding-measured b{color:#0B7F72}'
    '.finding-card p{color:#172033;line-height:1.5;margin:10px 0 0}'
    '@media(max-width:800px){.finding-grid{grid-template-columns:1fr}}'
    '</style>'
)
CUE_STYLE = (
    '<style>'
    '.cue-box{background:#ECFAF7;border-radius:12px;padding:12px 16px;margin-bottom:12px}'
    '.cue-box > strong{display:block;color:#0B5F56;margin-bottom:4px}'
    '.cue-row{display:flex;align-items:flex-start;gap:10px;color:#1E293B;line-height:1.5;margin-top:6px}'
    '.cue-row span{color:#0E9F8E;font-weight:700}'
    '</style>'
)
# Research citations as small chips, and the research card heading.
RESEARCH_STYLE = (
    '<style>'
    'a.research-cite{display:inline-block;font-size:.72rem;font-weight:700;color:#0B7F72;background:#E2F5F2;'
    'border-radius:5px;padding:0 5px;margin-left:2px;text-decoration:none;vertical-align:1px}'
    '</style>'
)
RESEARCH_TITLE = "#### 📚 What research says"
RESEARCH_CAPTION = "From your paper library. Every sentence is checked against the source it cites."
CHAT_AVATAR_STYLE = (
    '<style>'
    '[data-testid="stChatMessageAvatarAssistant"]{background-color:#475569;color:white}'
    '[data-testid="stChatMessageAvatarUser"]{background-color:#0E9F8E;color:white}'
    '</style>'
)
THINKING_INDICATOR = (
    '<style>'
    '.chat-thinking{display:flex;align-items:center;gap:5px;min-height:2rem;color:#0E9F8E}'
    '.chat-thinking span{width:6px;height:6px;border-radius:50%;background:currentColor;'
    'animation:chat-thinking-pulse 1.2s ease-in-out infinite}'
    '.chat-thinking span:nth-child(2){animation-delay:.15s}'
    '.chat-thinking span:nth-child(3){animation-delay:.3s}'
    '@keyframes chat-thinking-pulse{0%,100%{opacity:.35}50%{opacity:1}}'
    '@media(prefers-reduced-motion:reduce){.chat-thinking span{animation:none}}'
    '</style>'
    '<div class="chat-thinking" role="status" aria-label="Preparing a reply">'
    '<span></span><span></span><span></span></div>'
)


# Cached as a resource so research jobs survive script reruns.
@st.cache_resource(show_spinner=False)
def research_executor():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="coaching-research")


def collect_research(analysis: dict) -> bool:
    """Append finished research to the notes without waiting; True when a job was collected."""
    job = analysis.get("research_job")
    if job is None or not job.done():
        return False
    del analysis["research_job"]
    try:
        analysis["coaching_notes"] += job.result()
    except Exception as error:
        analysis["research_error"] = str(error)
    # Free the search model and PyTorch's cached GPU memory, which the chat model needs.
    if not release_knowledge_gpu() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    # Ollama keeps a model split onto the CPU while the GPU was full: unload it so the next reply reloads it on the GPU.
    client = Client(host=config.ollama_host)
    try:
        if any(entry.model == config.agent_model and entry.size_vram < entry.size for entry in client.ps().models):
            client.generate(model=config.agent_model, keep_alive=0)
    except (ConnectionError, RequestError, ResponseError):
        pass  # the chat still works, only slower
    return True


# A fragment so only this status reruns each second until research finishes.
@st.fragment(run_every=1)
def render_research_status(analysis: dict) -> None:
    if collect_research(analysis):
        st.rerun()
    with st.container(border=True):
        st.markdown(RESEARCH_TITLE)
        st.status("Checking research...", state="running")


def render_coaching_analysis(analysis: dict, model: str) -> None:
    """Show the coaching notes, generating them first and starting research in the background."""
    st.subheader("Coaching notes")
    collect_research(analysis)
    if analysis["coaching_notes"] is None:
        try:
            with st.spinner("Reviewing measurements..."):
                chunks = coaching_notes(
                    model, analysis["report"], analysis["pose_metadata"],
                    research_log=Path(analysis["pose_path"]).with_name("research.json"),
                )
                # The first chunk is the coaching text; the rest is research, joined in the background.
                notes = next(chunks, "")
                if notes:
                    analysis["research_job"] = research_executor().submit("".join, chunks)
                analysis["coaching_notes"] = notes
        except Exception as error:
            analysis["coaching_notes"] = ""
            st.error(f"Could not generate the automatic analysis: {error}")
    if not analysis["coaching_notes"]:
        st.warning("Automatic analysis was unavailable. You can still ask about the report below.")
        return

    # Split the notes into their sections: observations, cues and research.
    coaching, _, research = analysis["coaching_notes"].partition("**Research Context**")
    sections = re.split(r"(?im)^### (Key observations|Cues for next session)\s*$", coaching.strip())
    parts = {name.lower(): content.strip() for name, content in zip(sections[1::2], sections[2::2])}
    observations = parts.get("key observations", "")
    render_observations(observations, observations or coaching)
    render_cues(re.findall(r"(?m)^[-*]\s+(.+)$", parts.get("cues for next session", "")))
    if research:
        # Findings with citation chips, and the references listed below them.
        findings, _, references = research.strip().partition("### References")
        findings = re.sub(r"\[(\d+)\]\((\S+?)\)", r'<a class="research-cite" href="\2" target="_blank">\1</a>', findings)
        st.html(RESEARCH_STYLE)
        with st.container(border=True):
            st.markdown(RESEARCH_TITLE)
            st.caption(RESEARCH_CAPTION)
            st.markdown(findings, unsafe_allow_html=True)
            if references.strip():
                st.markdown("**References**")
                st.markdown(references.strip())
    if "research_error" in analysis:
        st.warning(f"Could not check research: {analysis['research_error']}")


def render_observations(observations: str, fallback: str) -> None:
    """Show bold-titled bullet findings as cards, or each paragraph of the fallback text."""
    # Bullets read "- **Title**: detail", with an optional indented interpretation line.
    findings = re.findall(
        r"(?m)^[ \t]*[-*][ \t]+\*\*(.+?)\*\*[ \t]*[:—-]?[ \t]*(.+)$"
        r"(?:\n[ \t]{2,}(\S[^\n]*))?",
        observations,
    )
    if not findings:
        for index, paragraph in enumerate(re.split(r"\n\s*\n", fallback.strip())):
            with st.container(border=True):
                st.markdown(f"**Observation {index + 1}**")
                st.markdown(paragraph)
        return
    cards = []
    for index, (title, detail, interpretation) in enumerate(findings):
        title = title.rstrip(": ")
        kind = "Main finding" if index == 0 else next(
            (label for pattern, label in FINDING_KINDS if re.search(pattern, title, re.I)), "Across repetitions"
        )
        measured = MEASURED_VALUE.sub(lambda match: f"<b>{match[0]}</b>", escape(detail))
        explanation = f"<p>{escape(interpretation)}</p>" if interpretation else ""
        cards.append(
            f'<div class="finding-card"><div class="finding-kind">{kind}</div><h4>{escape(title)}</h4>'
            f'<div class="finding-measured">{measured}</div>{explanation}</div>'
        )
    st.html(f'{FINDING_STYLE}<div class="finding-grid">{"".join(cards)}</div>')


def render_cues(cues: list[str]) -> None:
    """Show the cues as a checklist, keeping their bold markdown."""
    if not cues:
        return
    rows = []
    for cue in cues:
        formatted = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(cue))
        rows.append(f'<div class="cue-row"><span>✓</span><div>{formatted}</div></div>')
    st.html(f'{CUE_STYLE}<div class="cue-box"><strong>For your next session</strong>{"".join(rows)}</div>')


def render_chat(analysis: dict, model: str) -> None:
    """Show the conversation and answer new questions about the report."""
    report = analysis["report"]
    st.subheader("Ask your coach")
    st.html(CHAT_AVATAR_STYLE)
    chat_history = st.container()
    with chat_history:
        for message in analysis["messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Wait for the research: it shares the local models and is part of the chat's context.
    researching = "research_job" in analysis
    # Suggested questions filled with the report's own movement and highlighted measurement names.
    suggestions = []
    if report["movements"]:
        name = report["definitions"]["movement_types"][report["movements"][0]["type"]]["name"]
        metric = next(iter(highlighted_metrics(report)), None)
        if metric and len(report["movements"]) > 1:
            suggestions.append(f"Which {name} had the highest {metric[0].lower()}?")
        if metric:
            suggestions.append(f"What does {metric[0].lower()} measure?")
        suggestions.append("What should I work on next?")
    suggested = st.pills(
        "Suggested questions", suggestions, label_visibility="collapsed", disabled=researching,
        key=f"suggested_{analysis['pose_path']}_{len(analysis['messages'])}",  # a new key after each question clears the choice
    ) if suggestions else None
    question = st.chat_input(
        "Available when the research context is ready" if researching else "Ask about the motion or coaching observations",
        disabled=researching,
    ) or suggested
    if not question:
        return
    analysis["messages"].append({"role": "user", "content": question})
    with chat_history:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            reply = st.empty()
            reply.html(THINKING_INDICATOR)
            try:
                answer = follow_up_answer(
                    model, report, analysis["messages"], analysis["pose_metadata"],
                    coaching_summary=analysis["coaching_notes"] if report["movements"] else None,
                    chat_log=Path(analysis["pose_path"]).with_name("chat.json"),
                )
            except Exception as error:
                reply.error(f"Could not reach the local model: {error}")
            else:
                reply.markdown(answer)
                analysis["messages"].append({"role": "assistant", "content": answer})
