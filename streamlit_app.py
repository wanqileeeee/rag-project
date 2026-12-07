from __future__ import annotations

import hashlib
from typing import Any, Sequence
from uuid import uuid4

import streamlit as st

from utility import check_password
from utils.rag import (
    CORPUS_URLS,
    OFFICIAL_PDF_DIR,
    CorpusLoadResult,
    RAGError,
    RAGResponse,
    SourceCitation,
    add_documents_to_retriever,
    answer_question,
    build_setup_guide,
    NRIC_PATTERN,
    create_retriever,
    escape_dollars,
    escape_markdown_label,
    generate_chat_title,
    is_openai_configured,
    load_corpus,
    load_uploaded_document,
)


@st.cache_resource(show_spinner=False)
def get_official_index() -> CorpusLoadResult:
    return load_corpus()


def render_sources(sources: Sequence[SourceCitation]) -> None:
    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            label = source.label or source.source
            if source.url:
                st.markdown(
                    f"- [{escape_markdown_label(label)}](<{source.url}>)"
                )
            else:
                qualifier = (
                    " (user-provided)" if source.kind == "user_upload" else ""
                )
                st.text(f"- {label}{qualifier}")


def index_uploaded_files(
    uploaded_files: Sequence[Any],
    chat: dict[str, Any],
) -> list[str]:
    indexed_hashes = chat.setdefault("indexed_upload_hashes", set())
    retriever = chat.get("upload_retriever")
    added_names = []

    for uploaded_file in uploaded_files:
        content = uploaded_file.getvalue()
        fingerprint = hashlib.sha256(
            uploaded_file.name.encode("utf-8") + b"\0" + content
        ).hexdigest()
        if fingerprint in indexed_hashes:
            continue

        documents = load_uploaded_document(uploaded_file.name, content)
        if retriever is None:
            retriever = create_retriever(documents)
        else:
            add_documents_to_retriever(retriever, documents)

        indexed_hashes.add(fingerprint)
        chat["upload_retriever"] = retriever
        chat.setdefault("uploaded_names", []).append(uploaded_file.name)
        added_names.append(uploaded_file.name)

    return added_names


def render_chat_response(chat: dict[str, Any], response: RAGResponse) -> None:
    chat["messages"].append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
        }
    )


CHAT_KINDS = {
    "qa": "New Q&A chat",
    "guide": "New setup guide",
}


def render_messages(chat: dict[str, Any]) -> None:
    for message in chat["messages"]:
        avatar = "✈️" if message["role"] == "assistant" else "👤"
        with st.chat_message(message["role"], avatar=avatar):
            content = message["content"]
            st.markdown(
                content if message["role"] == "assistant" else escape_dollars(content)
            )
            if message.get("attachments"):
                st.caption("Attached: " + ", ".join(message["attachments"]))
            if message.get("sources"):
                render_sources(message["sources"])


OWNER_OPTIONS = ["1", "2", "3 or more"]
PREMISES_OPTIONS = ["Home-based", "Commercial premises", "Online only", "Not decided"]
REVENUE_OPTIONS = [
    "Below S$100,000",
    "S$100,000–S$499,999",
    "S$500,000–S$999,999",
    "S$1,000,000 or more",
    "Not sure",
]


def profile_summary(profile: dict[str, str]) -> str:
    owners = profile["owner_count"]
    return (
        f"Setup guide for: {profile['activity']} · {owners} "
        f"owner{'' if owners == '1' else 's'} · {profile['premises']} · "
        f"expected revenue {profile['revenue']}"
    )


def create_chat(kind: str = "qa") -> dict[str, Any]:
    return {
        "id": uuid4().hex,
        "kind": kind,
        "title": CHAT_KINDS[kind],
        "messages": [],
        "upload_retriever": None,
        "indexed_upload_hashes": set(),
        "uploaded_names": [],
    }


def chat_title(text: str) -> str:
    title = " ".join(text.split())
    return title if len(title) <= 36 else f"{title[:33].rstrip()}..."


def initialize_chats() -> None:
    if "chats" not in st.session_state:
        chat = create_chat()
        chat["messages"] = st.session_state.pop("chat_messages", [])
        chat["upload_retriever"] = st.session_state.pop("upload_retriever", None)
        chat["indexed_upload_hashes"] = st.session_state.pop(
            "indexed_upload_hashes", set()
        )
        chat["uploaded_names"] = st.session_state.pop("uploaded_names", [])
        first_question = next(
            (
                message["content"]
                for message in chat["messages"]
                if message.get("role") == "user"
            ),
            "",
        )
        if first_question:
            chat["title"] = chat_title(first_question)
        st.session_state["chats"] = [chat]
        st.session_state["active_chat_id"] = chat["id"]

    for chat in st.session_state["chats"]:
        chat.setdefault("kind", "qa")
        if chat["title"] == "New chat":
            chat["title"] = CHAT_KINDS[chat["kind"]]
    chat_ids = {chat["id"] for chat in st.session_state["chats"]}
    if st.session_state.get("active_chat_id") not in chat_ids:
        st.session_state["active_chat_id"] = st.session_state["chats"][0]["id"]


st.set_page_config(
    page_title="BizStart",
    page_icon="✈️",
    layout="centered",
    initial_sidebar_state="expanded",
)
if not check_password():
    st.stop()

PAGES = {
    "new": "New chat",
    "chat": "Chat",
    "about": "About Us",
    "methodology": "Methodology",
}

st.markdown(
    """
    <style>
    .main .block-container {
        max-width: 820px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.8rem 1rem;
        border-radius: 0.8rem;
    }
    [data-testid="stChatInput"] {
        border-radius: 1rem;
    }

    /* Sidebar: flat, left-aligned rows like a chat app's navigation. */
    section[data-testid="stSidebar"] .stButton button {
        justify-content: flex-start;
        width: 100%;
        min-height: 2.1rem;
        padding: 0.3rem 0.65rem;
        border: none;
        border-radius: 0.5rem;
        background: transparent;
        box-shadow: none;
        font-weight: 400;
    }
    section[data-testid="stSidebar"] .stButton button > div {
        justify-content: flex-start;
        width: 100%;
        min-width: 0;
    }
    section[data-testid="stSidebar"] .stButton button p {
        overflow: hidden;
        text-align: left;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        background: rgba(128, 128, 128, 0.14);
    }
    section[data-testid="stSidebar"] .stButton button:focus:not(:active) {
        box-shadow: none;
    }
    section[data-testid="stSidebar"] [class*="st-key-active-"] button {
        background: rgba(128, 128, 128, 0.22);
        font-weight: 600;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.1rem;
    }
    /* Brand sits in the sidebar header row, next to the collapse button. */
    [data-testid="stSidebarHeader"] {
        align-items: center;
    }
    [data-testid="stLogoSpacer"] {
        display: flex;
        flex: 1;
        align-items: center;
    }
    [data-testid="stLogoSpacer"]::after {
        content: "✈️ BizStart";
        padding-left: 0.65rem;
        font-size: 1.45rem;
        font-weight: 700;
        white-space: nowrap;
    }
    /* Keep the collapse/expand controls visible instead of hover-only. */
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] *,
    [data-testid="stExpandSidebarButton"],
    [data-testid="stExpandSidebarButton"] * {
        visibility: visible !important;
        opacity: 1 !important;
    }
    /* Padding (not margin) keeps labels inside their own row, so they never
       overlap the button below; left padding matches the button text. */
    /* Streamlit pulls markdown up with a -1rem bottom margin; cancel it here. */
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.sidebar-label) {
        margin-bottom: 0;
    }
    .sidebar-label {
        padding: 0.9rem 0.65rem 0.35rem;
        margin: 0;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        opacity: 0.6;
    }

    /* Example questions: four equal cards with centred text. */
    .st-key-examples .stButton button {
        height: 5.5rem;
        width: 100%;
        padding: 0.75rem 1rem;
        border: 1px solid rgba(128, 128, 128, 0.3);
        border-radius: 0.9rem;
        background: transparent;
        white-space: normal;
    }
    .st-key-examples .stButton button:hover {
        border-color: rgba(128, 128, 128, 0.6);
        background: rgba(128, 128, 128, 0.08);
    }
    .st-key-examples .stButton button p {
        font-size: 0.95rem;
        line-height: 1.35;
        text-align: center;
    }
    .st-key-chooser .stButton button {
        height: 9rem;
        padding: 1rem 1.25rem;
        border: 1px solid rgba(128, 128, 128, 0.3);
        border-radius: 0.9rem;
        background: transparent;
        white-space: normal;
    }
    .st-key-chooser .stButton button:hover {
        border-color: rgba(128, 128, 128, 0.6);
        background: rgba(128, 128, 128, 0.08);
    }
    .st-key-chooser .stButton button > div > span {
        flex-direction: column;
        align-items: center;
        gap: 0.5rem;
    }
    .st-key-chooser .stButton button p {
        display: block !important;
    }
    .st-key-chooser .stButton button p + p {
        font-size: 0.88rem;
        opacity: 0.75;
    }
    .st-key-chooser .stButton button * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    .st-key-chooser .stButton button [data-testid="stIconMaterial"] {
        font-size: 1.6rem;
    }
    .st-key-chooser .stButton button p {
        line-height: 1.4;
        margin: 0 0 0.35rem;
        text-align: center;
    }
    .empty-state {
        text-align: center;
        margin: 3.5rem 0 1.5rem;
    }
    .empty-state h2 {
        font-weight: 600;
        padding-bottom: 0.25rem;
    }
    .empty-state p {
        opacity: 0.7;
    }
    .empty-state [data-testid="stHeaderActionElements"],
    .empty-state a {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

official_index = st.session_state.get("official_index")
load_error = st.session_state.get("official_load_error")
if official_index is None and load_error is None:
    if not is_openai_configured():
        load_error = (
            "Add OPENAI_API_KEY to `.env` to load and search official guidance."
        )
    else:
        try:
            with st.spinner("Loading official Singapore business guidance..."):
                official_index = get_official_index()
            st.session_state["official_index"] = official_index
            st.session_state.pop("official_load_error", None)
        except (RAGError, OSError, ValueError) as exc:
            load_error = f"Official guidance could not be loaded: {exc}"
            st.session_state["official_load_error"] = load_error

official_retriever = (
    official_index.retriever if official_index is not None else None
)
source_warnings = official_index.warnings if official_index is not None else ()

initialize_chats()
active_chat = next(
    chat
    for chat in st.session_state["chats"]
    if chat["id"] == st.session_state["active_chat_id"]
)

page = st.session_state.setdefault("page", "new")
if page not in PAGES:
    page = st.session_state["page"] = "new"


def nav_button(label: str, key: str, active: bool, icon: str | None = None) -> bool:
    # Active rows get an "active-" key so the CSS can highlight them.
    with st.container(key=f"{'active' if active else 'nav'}-{key}"):
        return st.button(
            label, key=f"button-{key}", icon=icon, type="tertiary", width="stretch"
        )


def go_to(target: str) -> None:
    st.session_state["page"] = target
    st.rerun()


def is_empty_chat(chat: dict[str, Any]) -> bool:
    return not (
        chat["messages"] or chat["uploaded_names"]
    )


def start_chat(kind: str) -> None:
    # Reuse an untouched chat of the same kind instead of piling up empty ones.
    chat = next(
        (
            existing
            for existing in st.session_state["chats"]
            if existing["kind"] == kind and is_empty_chat(existing)
        ),
        None,
    )
    if chat is None:
        chat = create_chat(kind)
        st.session_state["chats"].insert(0, chat)
    st.session_state["active_chat_id"] = chat["id"]
    go_to("chat")


with st.sidebar:
    if nav_button("New chat", "new-chat", page == "new", icon=":material/add:"):
        go_to("new")

    for kind, heading in (
        ("guide", "Business setup guides"),
        ("qa", "Q&A chats"),
    ):
        # Hide empty chats unless they are open, so Recents only shows real work.
        chats = [
            chat
            for chat in st.session_state["chats"]
            if chat["kind"] == kind
            and (
                not is_empty_chat(chat)
                or (page == "chat" and chat["id"] == active_chat["id"])
            )
        ]
        if not chats:
            continue
        st.markdown(f'<div class="sidebar-label">{heading}</div>', unsafe_allow_html=True)
        for chat in chats:
            is_active = page == "chat" and chat["id"] == active_chat["id"]
            if nav_button(chat["title"], f"chat-{chat['id']}", is_active):
                st.session_state["active_chat_id"] = chat["id"]
                go_to("chat")

    st.markdown('<div class="sidebar-label">Project</div>', unsafe_allow_html=True)
    if nav_button("About Us", "about", page == "about", icon=":material/info:"):
        go_to("about")
    if nav_button(
        "Methodology", "methodology", page == "methodology", icon=":material/schema:"
    ):
        go_to("methodology")

    st.caption(
        "Chats and uploaded reference documents stay in this browser session."
    )

if page == "new":
    st.markdown(
        '<div class="empty-state"><h2>What would you like to do?</h2>'
        "<p>Pick a tool to start a new chat.</p></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="chooser"):
        guide_column, qa_column = st.columns(2)
        with guide_column:
            if st.button(
                "**Business setup guide**\n\nTell us about your business and get a "
                "suggested structure plus a licence checklist.",
                key="start-guide",
                icon=":material/checklist:",
                width="stretch",
            ):
                start_chat("guide")
        with qa_column:
            if st.button(
                "**Q&A bot**\n\nAsk anything about registration, GST, licences or "
                "selling online, with cited official sources.",
                key="start-qa",
                icon=":material/chat:",
                width="stretch",
            ):
                start_chat("qa")
    if official_retriever is None:
        st.info("The tools will be ready when official guidance has loaded.")

if page == "about":
    st.title("About Us")
    st.write(
        "BizStart is a Singapore-focused retrieval-augmented generation (RAG) "
        "assistant for people starting or operating a small business."
    )
    st.subheader("Project scope")
    st.write(
        "The project helps users find, interpret, and organise publicly available "
        "Singapore business guidance. It is designed around business registration, "
        "ownership structures, GST, home-based businesses, online selling, and "
        "licences or permits. It does not replace formal legal, tax, or regulatory advice."
    )
    st.subheader("Objectives")
    st.markdown(
        """
- Make Singapore business guidance easier to discover and navigate.
- Answer questions using evidence retrieved from official sources and named user references.
- Produce a personalised setup checklist grounded in the user's activity, ownership,
  premises, and revenue inputs.
- Preserve source transparency through page-level or document-level citations.
- Clearly indicate when indexed evidence is unavailable or insufficient.
"""
    )
    st.subheader("Data sources")
    st.write(
        "The shared corpus combines Singapore government web guidance from ACRA, CPF, "
        "GoBusiness, URA, and IRAS; TikTok Shop Singapore guidance; Singapore Customs "
        "guidance; and locally stored, text-searchable Singapore government PDFs."
    )
    st.markdown(
        """
The current local PDF collection covers HDB/URA home-business schemes and SFA
licence/permit requirements, fees, applications, and temporary fair operations.
The app also accepts PDF and UTF-8 TXT references uploaded within an individual chat.
Uploaded references are session-owned and are used only in that chat.
"""
    )
    st.subheader("Features")
    st.markdown(
        """
- **Business Q&A:** conversational answers with short-query follow-up context,
  official evidence, user-uploaded evidence, and citations.
- **Personalised guide setup:** a generated structure comparison and licence/next-steps
  checklist for the supplied business profile.
- **Multiple chats:** separate browser-session chat histories and uploaded references.
- **Source status:** indexed-source counts, load errors, unavailable sources, and
  reload controls.
- **Documentation:** this About Us page and the accompanying Methodology page.
"""
    )
    st.info(
        "For information only—not legal or tax advice. Confirm current "
        "requirements with ACRA, GoBusiness, and IRAS."
    )

    if load_error:
        st.warning(load_error)
        if is_openai_configured() and st.button("Retry loading official guidance"):
            st.session_state.pop("official_load_error", None)
            st.rerun()

    if source_warnings:
        st.warning(
            "Some official sources could not be indexed. Answers can only use "
            "sources that were successfully indexed."
        )
        with st.expander("Official sources not indexed"):
            for warning in source_warnings:
                if warning.source.startswith(("http://", "https://")):
                    st.markdown(
                        f"- [{warning.source}]({warning.source}) — {warning.message}"
                    )
                else:
                    st.markdown(f"- `{warning.source}` — {warning.message}")

    with st.expander("Official source collection", expanded=True):
        unavailable_sources = {warning.source for warning in source_warnings}
        for url in CORPUS_URLS:
            status = " — not indexed" if url in unavailable_sources else ""
            st.markdown(f"- [{url}]({url}){status}")
        st.caption(f"Local PDFs: `{OFFICIAL_PDF_DIR}`")
        if OFFICIAL_PDF_DIR.exists():
            for pdf_path in sorted(OFFICIAL_PDF_DIR.iterdir()):
                if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
                    continue
                status = (
                    " — not indexed"
                    if str(pdf_path) in unavailable_sources
                    or pdf_path.name in unavailable_sources
                    else ""
                )
                st.text(f"- {pdf_path.name}{status}")

    if st.button("Reload official sources", icon=":material/refresh:"):
        get_official_index.clear()
        st.session_state.pop("official_index", None)
        st.session_state.pop("official_load_error", None)
        st.rerun()

    st.caption(
        "Document text and retrieved excerpts are sent to OpenAI for embeddings "
        "and answer generation. Do not attach confidential or sensitive material."
    )

if page == "chat" and active_chat["kind"] == "qa":
    chat_messages = active_chat["messages"]
    if not chat_messages:
        st.markdown(
            '<div class="empty-state"><h2>What would you like to know?</h2>'
            "<p>Ask about business registration, GST, business structures, home "
            "businesses, licences or selling online.</p></div>",
            unsafe_allow_html=True,
        )
        examples = (
            "When do I need to register for GST?",
            "How is an LLP different from a Pte Ltd?",
            "Can I run a food business from home?",
            "What licences does an online shop need?",
        )
        question = None
        with st.container(key="examples"):
            for row_start in (0, 2):
                example_columns = st.columns(2)
                for column, example in zip(
                    example_columns,
                    examples[row_start : row_start + 2],
                ):
                    with column:
                        if st.button(
                            example,
                            key=f"example-{row_start}-{example}",
                            use_container_width=True,
                            disabled=official_retriever is None,
                        ):
                            question = example
    else:
        question = None

    if active_chat["uploaded_names"]:
        st.caption(
            "References in this chat: "
            + ", ".join(active_chat["uploaded_names"])
        )

    render_messages(active_chat)

    submission = st.chat_input(
        "Message BizStart or add a reference...",
        disabled=official_retriever is None,
        accept_file="multiple",
        file_type=["pdf", "txt"],
        key=f"chat-input-{active_chat['id']}",
    )
    submitted_files = []
    if submission is not None:
        if isinstance(submission, str):
            question = submission
        else:
            question = submission.text
            submitted_files = submission.files
        if question and NRIC_PATTERN.search(question):
            # Never send NRIC numbers to OpenAI.
            st.warning(
                "Please don't share your NRIC or other personal identifiers. "
                "BizStart doesn't need them. Ask your question without it."
            )
            question = None

    attachment_names = []
    upload_failed = False
    if submitted_files:
        try:
            with st.spinner("Reading and indexing reference documents..."):
                attachment_names = index_uploaded_files(
                    submitted_files,
                    active_chat,
                )
            if attachment_names:
                st.success(
                    f"Added {len(attachment_names)} reference document(s) to this chat."
                )
            else:
                st.info("These reference documents are already in this chat.")
        except (RAGError, OSError, ValueError) as exc:
            st.error(f"Could not add reference documents: {exc}")
            attachment_names = []
            upload_failed = True

    if question or (submitted_files and not upload_failed):
        if question:
            message_content = question
        else:
            message_content = (
                "Added reference documents."
                if attachment_names
                else "These reference documents are already in this chat."
            )
        active_chat["messages"].append(
            {
                "role": "user",
                "content": message_content,
                "attachments": (
                    [uploaded_file.name for uploaded_file in submitted_files]
                    if not upload_failed
                    else []
                ),
            }
        )
        if active_chat["title"] == CHAT_KINDS["qa"]:
            if question:
                try:
                    active_chat["title"] = generate_chat_title(question)
                except RAGError as exc:
                    st.warning(f"Could not generate a chat title: {exc}")
            elif submitted_files:
                active_chat["title"] = chat_title(
                    f"References: {submitted_files[0].name}"
                )
        if not question:
            st.rerun()

        history = list(active_chat["messages"][:-1])
        try:
            with st.spinner("Searching official guidance..."):
                response = answer_question(
                    question,
                    official_retriever=official_retriever,
                    upload_retriever=active_chat["upload_retriever"],
                    history=history,
                )
            render_chat_response(active_chat, response)
        except (RAGError, OSError, ValueError) as exc:
            render_chat_response(
                active_chat,
                RAGResponse(
                    answer=f"Could not answer this question: {exc}",
                    sources=[],
                )
            )
        st.rerun()

    if official_retriever is None:
        st.info("The chat will be ready when official guidance has loaded.")

def render_setup_form(chat: dict[str, Any], *, regenerate: bool) -> None:
    # Defaults come from the saved profile, so the form keeps its values after
    # the user visits another page and comes back.
    profile = chat.get("profile") or {}
    with st.form(f"business_setup_form-{chat['id']}", border=not regenerate):
        activity = st.text_input(
            "What will your business do?",
            value=profile.get("activity", ""),
            placeholder="e.g. home-based bakery, TikTok shop, freelance design",
        )
        owner_count = st.selectbox(
            "Number of owners",
            OWNER_OPTIONS,
            index=OWNER_OPTIONS.index(profile.get("owner_count", "1")),
        )
        premises = st.selectbox(
            "Where will it operate?",
            PREMISES_OPTIONS,
            index=PREMISES_OPTIONS.index(profile.get("premises", "Home-based")),
        )
        revenue = st.selectbox(
            "Expected annual revenue",
            REVENUE_OPTIONS,
            index=REVENUE_OPTIONS.index(profile.get("revenue", "Below S$100,000")),
        )
        submitted = st.form_submit_button(
            "Regenerate my setup guide" if regenerate else "Create my setup guide",
            type="primary",
            width="stretch",
            disabled=official_retriever is None,
        )

    if not submitted:
        return
    if not activity.strip():
        st.error("Describe your business activity to generate a relevant guide.")
        return
    if NRIC_PATTERN.search(activity):
        st.error("Please remove your NRIC or other personal identifiers.")
        return

    new_profile = {
        "activity": activity.strip(),
        "owner_count": owner_count,
        "premises": premises,
        "revenue": revenue,
    }
    try:
        with st.spinner("Finding guidance for your business..."):
            result = build_setup_guide(
                **new_profile,
                official_retriever=official_retriever,
                upload_retriever=chat["upload_retriever"],
            )
    except (RAGError, OSError, ValueError) as exc:
        st.error(f"Could not generate the setup guide: {exc}")
        return

    # The guide becomes the first turn of the chat so follow-ups can build on it.
    chat["profile"] = new_profile
    chat["messages"] = [
        {"role": "user", "content": profile_summary(new_profile)},
        {"role": "assistant", "content": result.answer, "sources": result.sources},
    ]
    chat["title"] = chat_title(new_profile["activity"].capitalize())
    st.rerun()


if page == "chat" and active_chat["kind"] == "guide":
    if not active_chat["messages"]:
        st.subheader("Build your business setup guide")
        st.write(
            "Tell us a little about your plan. BizStart will retrieve relevant "
            "Singapore guidance and organise it into suggested next steps. "
            "You can ask follow-up questions once your guide is ready."
        )
        st.info(
            "For information only—not legal or tax advice. Confirm current "
            "requirements with ACRA, GoBusiness, and IRAS."
        )
        render_setup_form(active_chat, regenerate=False)
    else:
        with st.expander("Business profile", icon=":material/tune:"):
            st.caption(
                "Change your answers and regenerate. This replaces the guide and "
                "clears follow-up questions in this chat."
            )
            render_setup_form(active_chat, regenerate=True)

        render_messages(active_chat)

        follow_up = st.chat_input(
            "Ask a follow-up about your setup guide...",
            disabled=official_retriever is None,
            key=f"guide-input-{active_chat['id']}",
        )
        if follow_up and NRIC_PATTERN.search(follow_up):
            st.warning(
                "Please don't share your NRIC or other personal identifiers. "
                "BizStart doesn't need them. Ask your question without it."
            )
        elif follow_up:
            messages = active_chat["messages"]
            # Always keep the profile and guide in context, plus recent turns.
            history = messages[:2] + messages[2:][-4:]
            messages.append({"role": "user", "content": follow_up})
            try:
                with st.spinner("Searching official guidance..."):
                    response = answer_question(
                        follow_up,
                        official_retriever=official_retriever,
                        upload_retriever=active_chat["upload_retriever"],
                        history=history,
                    )
                render_chat_response(active_chat, response)
            except (RAGError, OSError, ValueError) as exc:
                render_chat_response(
                    active_chat,
                    RAGResponse(
                        answer=f"Could not answer this question: {exc}",
                        sources=[],
                    ),
                )
            st.rerun()

    if official_retriever is None:
        st.info("The setup guide will be ready when official guidance has loaded.")

if page == "methodology":
    st.title("Methodology")
    st.write(
        "The following sections describe the implementation data flow and the "
        "processing sequence for each application use case."
    )

    st.subheader("Overall implementation")
    st.write(
        "BizStart follows a retrieval-augmented generation (RAG) pipeline. The "
        "steps are grouped by RAG stage, with the advanced RAG technique used at "
        "each stage in bold."
    )
    st.markdown(
        """
**Indexing (once at startup)**

1. BizStart checks for an OpenAI API key.
2. Official web pages are fetched by URL, and local PDFs are extracted page by
   page. Each PDF is mapped to its official page URL for citations.
3. Documents are split with a **recursive character splitter** into
   1,000-character chunks with 200-character overlap. It tries paragraph, then
   line, then sentence breaks, so related text stays together.
4. OpenAI text-embedding-3-small embeds the chunks into an in-memory Chroma
   vector store.

**Pre-retrieval: improving the query**

5. **Input guardrail:** messages containing an NRIC number are blocked before
   anything is sent to OpenAI.
6. **Query rewriting for follow-ups:** short follow-ups (under 10 words), such
   as "which is better for me?", are combined with the previous question so
   the search keeps its context.
7. **Multi-query decomposition:** GPT-4o-mini splits each question into up to
   four standalone sub-queries. Each is searched separately and the results are
   combined.
8. **Query routing by topic:** questions mentioning a condo, an HDB flat, a food
   business or importing get an extra targeted query, so the matching URA, HDB,
   SFA or Customs pages are always searched.
9. **Setup guide queries:** the setup guide builds fixed queries from the form
   (structure, ACRA registration, licences, GST, CPF), plus home-business or
   online-seller queries depending on the premises selected.

**Retrieval**

10. Each query uses **maximal marginal relevance (MMR)**: it fetches the 20
    closest chunks, then keeps the 6 that are both relevant and different from
    each other, so answers are not built on near-duplicate passages.

**Post-retrieval: refining the context and answer**

11. Duplicate passages across queries are removed, and each source gets a
    citation label (page title, or PDF title and page number).
12. GPT-4o-mini answers **using only the retrieved evidence**, guided by
    **few-shot examples** and rules: cite every claim, never state a figure that
    is not in the evidence, and correct false assumptions explicitly.
13. Citation markers are turned into clickable source links, and **only sources
    the answer actually cites** are listed, so refusals show no sources.
14. The setup guide's structure comparison table is built from fixed ACRA facts
    rather than generated, because legal limits such as partner counts must not
    be paraphrased.
"""
    )
    st.caption(
        "The OpenAI key is required for embeddings and answer generation. "
        "Source text and retrieved excerpts are sent to OpenAI."
    )

    st.subheader("Use case 1: Business Q&A")
    st.write(
        "A user asks a question, optionally in a chat containing uploaded references."
    )
    st.graphviz_chart(
        """
digraph qa {
    rankdir=LR;
    node [shape=box, style="rounded", fontname="Helvetica"];
    input [label="User question"];
    guard [shape=diamond, label="Contains NRIC?"];
    blocked [label="Warn user, nothing sent"];
    history [label="Last 6 chat messages"];
    split [label="LLM splits into\nsub-queries"];
    route [label="Add topic queries\n(condo, HDB, food, import)"];
    retrieve [label="MMR: up to 6 chunks\nper query and index"];
    evidence [label="Deduplicate citations\nand build evidence"];
    generate [label="GPT-4o-mini answer"];
    output [label="Answer + source markers"];
    input -> guard;
    guard -> blocked [label="yes"];
    guard -> split [label="no"];
    split -> route -> retrieve;
    history -> split [label="context for short questions"];
    retrieve -> evidence -> generate -> output;
}
"""
    )
    st.markdown(
        "- Short follow-up questions reuse the previous user question when generating retrieval queries.\n"
        "- The original question and generated topic queries run against official and uploaded indexes.\n"
        "- The prompt requires cited claims and limits numbers, rates, thresholds, and dates to exact figures in the evidence."
    )

    st.subheader("Use case 2: Personalised setup guide")
    st.write(
        "Each setup guide is its own chat. The form combines the user's activity, "
        "owner count, premises and revenue; the guide becomes the first answer, "
        "and the user can then ask follow-up questions about it."
    )
    st.graphviz_chart(
        """
digraph guide {
    rankdir=LR;
    node [shape=box, style="rounded", fontname="Helvetica"];
    form [label="Business profile form"];
    validate [shape=diamond, label="Activity entered?"];
    query [label="Build profile queries\n+ premises & topic queries"];
    retrieve [label="MMR: up to 6 chunks\nper query and index"];
    evidence [label="Deduplicate + combine evidence"];
    generate [label="Generate suggestion\n+ licence checklist"];
    table [label="Add fixed ACRA\nstructure table"];
    guide [label="Setup guide shown\nas first answer"];
    followup [label="Follow-up questions\n(profile + guide as context)"];
    form -> validate;
    validate -> query [label="yes"];
    validate -> form [label="no"];
    query -> retrieve -> evidence -> generate -> table -> guide -> followup;
}
"""
    )

    st.subheader("Use case 3: Add reference documents")
    st.write(
        "A PDF or UTF-8 TXT file uploaded to a chat creates chat-only retrieval evidence."
    )
    st.graphviz_chart(
        """
digraph upload {
    rankdir=LR;
    node [shape=box, style="rounded", fontname="Helvetica"];
    file [label="User uploads PDF or TXT"];
    type [shape=diamond, label="Supported type?"];
    extract [label="Extract text/page text"];
    hash [shape=diamond, label="Already indexed?"];
    chunk [label="Split + embed document"];
    index [label="Add to chat retriever"];
    reuse [label="Skip duplicate"];
    file -> type;
    type -> extract [label="yes"];
    type -> file [label="no"];
    extract -> hash;
    hash -> reuse [label="yes"];
    hash -> chunk [label="no"];
    chunk -> index;
}
"""
    )

    st.subheader("Use case 4: Load or reload official sources")
    st.write(
        "Official sources are loaded on first use or explicitly reloaded from the About Us page."
    )
    st.graphviz_chart(
        """
digraph corpus {
    rankdir=LR;
    node [shape=box, style="rounded", fontname="Helvetica"];
    trigger [label="App startup or reload"];
    fetch [label="Fetch web pages"];
    pdf [label="Read local PDF pages"];
    loadable [shape=diamond, label="Readable text?"];
    warning [label="Record source warning"];
    embed [label="Chunk + embed"];
    retriever [label="Create shared retriever"];
    trigger -> fetch;
    trigger -> pdf;
    fetch -> loadable;
    pdf -> loadable;
    loadable -> warning [label="no"];
    loadable -> embed [label="yes"];
    embed -> retriever;
}
"""
    )

    st.subheader("Grounding and failure handling")
    st.markdown(
        """
- Retrieval failures and missing source evidence return an explicit insufficient-evidence
  or unavailable-guidance message rather than inventing an answer.
- Fetch or parsing failures are retained as source warnings and do not automatically
  discard the successfully loaded part of the corpus.
- A source marker is de-duplicated by source name and PDF page number.
- OpenAI and document-load errors are translated into visible RAG error responses.
- Answers are informational, and the app directs users to confirm requirements with
  ACRA, GoBusiness, and IRAS or the relevant regulator.
"""
    )
