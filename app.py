"""Research Atlas Public — Unified Streamlit Application."""
from html import escape
import os
import threading
import re
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.chat import FocusChat, evidence_link
from research_atlas.chat_sessions import ChatSessionStore
from research_atlas.dashboard import period, show_groups
from research_atlas.dense import INDEX_DIR, DenseIndex, DenseUnavailable, build_index
from research_atlas.embedder import available_embedders
from research_atlas.evidence_graph import (
    PROOF_LABELS, authorship_proof, collaboration_profile_graph, evidence_graphs, graph_html,
    overview_graph, pair_papers_graph, ranking_graph, topic_proof,
)
from research_atlas.forecast import forecast_for_venue
from research_atlas.forecast_ui import show_forecast
from research_atlas.graph_forecast import graph_forecast_for_venue
from research_atlas.graph_forecast_ui import show_graph_forecast
from research_atlas.insights import PERIOD_ENDS, VENUES, build_view
from research_atlas.neo4j_graph import connect as neo4j_connect, reasoning_subgraph
from research_atlas.network_overview import network_summary
from research_atlas.network_ui import show_network
from research_atlas.pagerank import compute_focus_pagerank
from research_atlas.search_data import FocusCorpus
from research_atlas.slm import LocalOllamaSLM, OpenRouterSLM, SLMError, list_local_ollama_models, selectable_openrouter_models
from research_atlas.trends_ui import show_trends

st.set_page_config(page_title="Research Atlas", layout="wide", initial_sidebar_state="expanded")

PAGES = ["Xu hướng", "Mạng xã hội", "Nhóm nghiên cứu", "Dự báo", "Hỏi đáp GraphRAG"]
PAGE_SUBTITLES = {
    "Xu hướng": "Biến động chủ đề theo hai kỳ và quỹ đạo công bố qua từng năm",
    "Mạng xã hội": "Chỉ số thế giới nhỏ, PageRank đồng tác giả/trích dẫn, Louvain và k-core",
    "Nhóm nghiên cứu": "Cụm cộng tác Louvain, hạt nhân k-core và bằng chứng bài viết chung",
    "Dự báo": "Kiểm nghiệm 2025 theo tỷ trọng và tín hiệu đồ thị đồng tác giả/trích dẫn",
    "Hỏi đáp GraphRAG": "Trả lời dựa trên đồ thị tri thức, giữ nguyên căn cứ suy luận bên dưới",
}
QUICK_PROMPTS = [
    ("Liên hệ 2-hop tác giả", "Mối liên hệ giữa Jian-Yun Nie và Chenyang Wang?"),
    ("Phát hiện gian lận trên đồ thị", "Làm sao để phát hiện gian lận trên đồ thị?"),
    ("Nhóm nghiên cứu GNN", "Nhóm nào mạnh nhất về Graph Neural Networks?"),
    ("Xu hướng LLM ở KDD", "Xu hướng Large Language Models ở KDD thay đổi thế nào?"),
    ("PageRank tác giả", "Tác giả nào có PageRank cao nhất?"),
    ("Tính chất thế giới nhỏ", "Mạng đồng tác giả có tính thế giới nhỏ không?"),
]

APP_STYLE = """
<style>
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {
    max-width: 74rem;
    margin-inline: auto;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 4.25rem;
    padding-bottom: 2.5rem;
}
header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(6px);
}
[data-testid="stSidebar"] {
    background: #f8fafc;
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 228px;
    max-width: 264px;
}
[data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"] {
    opacity: 1 !important;
    visibility: visible !important;
    border-radius: .5rem;
    border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
    background: color-mix(in srgb, #ffffff 85%, transparent);
    transition: background .12s ease, border-color .12s ease;
}
[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stExpandSidebarButton"]:hover {
    border-color: #0f766e;
    background: color-mix(in srgb, #0f766e 10%, transparent);
}
.ra-brand {
    padding-bottom: .75rem;
    margin-bottom: .65rem;
    border-bottom: 1px solid #e2e8f0;
}
.ra-brand h2 {
    font-size: 1.28rem;
    font-weight: 700;
    letter-spacing: -.015em;
    color: #0f172a;
    margin: 0 0 .22rem 0;
}
.ra-brand p {
    font-size: .82rem;
    line-height: 1.38;
    color: #475569;
    margin: 0;
}
.ra-sidebar-note {
    margin-top: 1.25rem;
    padding: .75rem .85rem;
    border-radius: .7rem;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    font-size: .79rem;
    line-height: 1.48;
    color: #475569;
}
.ra-sidebar-note strong {
    display: block;
    color: #0f172a;
    font-size: .81rem;
    margin-bottom: .2rem;
}
.st-key-v2_session_list button { justify-content: flex-start; text-align: left; font-size: .86rem; }
.st-key-v2_session_list button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ra-header {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: .25rem .85rem;
    padding-bottom: .65rem;
    margin-bottom: .75rem;
    border-bottom: 1px solid color-mix(in srgb, currentColor 10%, transparent);
}
.ra-header h1 {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -.015em;
    margin: 0;
}
.ra-header span {
    font-size: .92rem;
    opacity: .72;
}
.st-key-v2_page [role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: .28rem !important;
    width: 100%;
    border-bottom: none;
    margin-bottom: .25rem;
}
.st-key-v2_page [role="radiogroup"] > div {
    width: 100%;
}
.st-key-v2_page label[data-testid="stRadioOption"] {
    width: 100%;
    box-sizing: border-box;
    margin: 0 !important;
    padding: .52rem .85rem !important;
    border-radius: .65rem;
    border: 1px solid transparent;
    background: transparent;
    cursor: pointer;
    transition: background .12s ease, border-color .12s ease, box-shadow .12s ease;
}
.st-key-v2_page label[data-testid="stRadioOption"]:hover {
    border-color: color-mix(in srgb, #0f766e 40%, transparent);
    background: color-mix(in srgb, #0f766e 8%, transparent);
}
.st-key-v2_page label[data-testid="stRadioOption"] > div > div:first-child {
    display: none;
}
.st-key-v2_page label[data-testid="stRadioOption"][data-selected="true"],
.st-key-v2_page label[data-testid="stRadioOption"]:has(input:checked) {
    background: #0f766e;
    border-color: #0f766e;
    color: #ffffff;
    box-shadow: 0 1px 3px rgba(15, 118, 110, 0.25);
}
.st-key-v2_page label[data-testid="stRadioOption"][data-selected="true"] *,
.st-key-v2_page label[data-testid="stRadioOption"]:has(input:checked) * {
    color: #ffffff !important;
    font-weight: 600;
}
.st-key-v2_group_metrics [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
.st-key-v2_group_metrics [data-testid="stColumn"],
.st-key-v2_group_metrics [data-testid="stColumn"] > div,
.st-key-v2_group_metrics [data-testid="stVerticalBlock"],
.st-key-v2_group_metrics [data-testid="stElementContainer"],
.st-key-v2_group_metrics [data-testid="stMetric"],
.st-key-v2_trend_shares [data-testid="stMetric"] {
    height: 100% !important;
}
.st-key-v2_group_metrics [data-testid="stVerticalBlock"] {
    display: flex !important;
    flex-direction: column !important;
}
.st-key-v2_group_metrics [data-testid="stElementContainer"] {
    flex: 1 1 auto !important;
}
.st-key-v2_group_metrics [data-testid="stMetricLabel"],
.st-key-v2_group_metrics [data-testid="stMetricLabel"] * {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}
.st-key-v2_group_metrics [data-testid="stMetricValue"],
.st-key-v2_group_metrics [data-testid="stMetricValue"] * {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    font-size: clamp(1.02rem, 1.65vw, 1.44rem) !important;
    line-height: 1.24 !important;
}
.st-key-v2_dialogue [data-testid="stChatMessage"] {
    background: transparent;
    padding-inline: 0;
}
.st-key-v2_dialogue [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: auto;
    width: fit-content;
    max-width: 82%;
    padding: .62rem 1rem;
    border-radius: 1.15rem;
    background: color-mix(in srgb, #0f766e 10%, transparent);
}
.st-key-v2_dialogue [data-testid="stChatMessageAvatarUser"] { display: none; }
.st-key-v2_dialogue .v2-turn { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.62; }
.st-key-v2_dialogue .v2-ref {
    color: #0f766e;
    font-size: .84em;
    font-weight: 650;
    text-decoration: none;
    white-space: nowrap;
}
.st-key-v2_dialogue .v2-ref:hover { text-decoration: underline; }
.ra-chat-meta {
    display: flex;
    flex-wrap: wrap;
    gap: .4rem;
    margin: .35rem 0 .2rem;
    font-size: .78rem;
    opacity: .76;
}
.st-key-v2_chat_welcome {
    padding-block: 1.5rem 1rem;
    text-align: center;
}
@media (min-width: 440px) and (max-width: 720px) {
    :is(.st-key-v2_scope_bar, .st-key-v2_trend_controls, .st-key-v2_group_filters) [data-testid="stHorizontalBlock"] {
        gap: .65rem;
    }
}
</style>
"""


def load_corpus():
    revision = (ROOT / "src/research_atlas/search_data.py").stat().st_mtime_ns
    return cached_corpus(revision)


@st.cache_resource
def cached_corpus(revision):
    return FocusCorpus()


@st.cache_data
def load_analysis(venue, end_year):
    return build_view(load_corpus(), venue, end_year)


@st.cache_data
def load_forecast(venue):
    return forecast_for_venue(load_corpus(), venue)


@st.cache_data
def load_graph_forecast(venue):
    return graph_forecast_for_venue(load_corpus(), venue)


@st.cache_data
def load_network():
    corpus = load_corpus()
    return network_summary(corpus), compute_focus_pagerank(corpus, top_k=20)


def dense_index_revision():
    return max((f.stat().st_mtime_ns for f in INDEX_DIR.glob("index*.npz")), default=None)


def ensure_dense_index():
    """Build the vector index with the embedding model in use if it does not exist yet (first run only)."""
    if "_dense_error" in st.session_state:
        return st.session_state["_dense_error"]
    error = None
    try:
        DenseIndex(load_corpus().papers)
    except DenseUnavailable:
        embedder = available_embedders()[0]
        bar = st.progress(0.0, text=f"Lần đầu chạy: dựng chỉ mục vector bằng {embedder.name} (vài phút)…")
        try:
            build_index(embedder, progress=lambda done, total: bar.progress(
                done / total, text=f"Dựng chỉ mục vector bằng {embedder.name}: {done}/{total} bài"))
        except DenseUnavailable as exc:
            error = str(exc)
        bar.empty()
    st.session_state["_dense_error"] = error
    return error


@st.cache_resource
def load_chat(dense_search, text_rank, index_revision, engine_revision):
    # Cached instances otherwise keep methods from the class loaded before a hot reload.
    chat = FocusChat(corpus=load_corpus(), dense_search=dense_search, text_rank=text_rank)
    # Direct questions only need FocusCorpus. Build extra graph indexes lazily.
    return chat


def engine_revision():
    package = ROOT / "src/research_atlas"
    return tuple((package / name).stat().st_mtime_ns
                 for name in ("chat.py", "planner.py", "task_paths.py", "verification.py", "offline.py",
                              "answering.py", "group_dialogue.py", "collaboration_profile.py",
                              "search_data.py", "semantic.py", "dense.py", "embedder.py"))


@st.cache_resource
def warm_up():
    """Load every page's data once, in the background, so switching pages never waits on a first-time load."""
    def work():
        offline = os.getenv("RA_OFFLINE") == "1"
        steps = (lambda: load_network(),
                 lambda: load_analysis(VENUES[0], PERIOD_ENDS[-1]),
                 lambda: load_forecast(VENUES[0]),
                 lambda: load_graph_forecast(VENUES[0]),
                 lambda: load_chat(not offline, "hybrid", dense_index_revision(), engine_revision()))
        for step in steps:
            try:
                step()
            except Exception:       # a failed warm-up only means that page loads on first visit, as before
                continue
    thread = threading.Thread(target=work, name="ra-warm-up", daemon=True)
    thread.start()
    return thread


SESSION_FILE = Path(os.environ.get("RA_CHAT_SESSIONS") or ROOT / ".chat_sessions" / "sessions.json")


@st.cache_resource
def session_store():
    return ChatSessionStore(SESSION_FILE)


_NEO4J = {"client": None, "failed_at": 0.0}


def neo4j_client():
    """(driver, database) for the local Neo4j, or None. A failed attempt is not retried for 20 seconds."""
    if _NEO4J["client"] is not None:
        return _NEO4J["client"]
    if time.monotonic() - _NEO4J["failed_at"] < 20:
        return None
    try:
        driver, database = neo4j_connect(timeout=2.0)
        driver.verify_connectivity()
        _NEO4J["client"] = (driver, database)
    except Exception:  # driver, auth, network and config errors all mean "use the in-memory fallback"
        _NEO4J["failed_at"] = time.monotonic()
    return _NEO4J["client"]


def reasoning_graph(result, corpus):
    """Subgraph of the answer's cited papers read from Neo4j; in-memory overview if Neo4j is unavailable."""
    if st.session_state.get("v2_answer_mode") == MODE_OFFLINE or result.get("intent") in {"author", "topic_ranking"}:
        return overview_graph(result, corpus), False
    client = neo4j_client()
    if client is not None:
        try:
            graph = reasoning_subgraph(*client, result, corpus)
            if graph is not None:
                return graph, True
        except Exception:
            _NEO4J["client"], _NEO4J["failed_at"] = None, time.monotonic()
    return overview_graph(result, corpus), False


def _new_session_state():
    """Back to an empty draft; the session is only created (and saved) once a question is sent."""
    st.session_state["v2_active_session"] = None
    st.session_state["author_picker_revision"] = st.session_state.get("author_picker_revision", 0) + 1
    st.session_state.pop("v2_last_question", None)


MODE_OFFLINE = "Không dùng API"
MODE_LOCAL = "Local"
MODE_CLOUD = "OpenRouter"
LOCAL_CHOICES = ["qwen3.5:4b", "qwen3.5:9b"]


@st.cache_resource
def local_model(name="qwen3.5:4b"):
    return LocalOllamaSLM(model=name, timeout=90 if name.endswith("9b") else 45)


def cloud_model(model_id):
    """OpenRouter client; the key is read from OPENROUTER_API_KEY in .env."""
    return OpenRouterSLM(model=model_id, timeout=60)


def cloud_key_configured():
    return OpenRouterSLM(model=selectable_openrouter_models()[0]).configured


@st.cache_data(ttl=25, show_spinner=False)
def ollama_ready():
    try:
        return True, set(list_local_ollama_models(timeout=1.0))
    except SLMError:
        return False, set()


def _scroll_main(position="top"):
    target = "0" if position == "top" else "el.scrollHeight"
    st.html(
        f"""<script>
        try {{
            const el = document.querySelector('[data-testid="stMain"]') || document.documentElement;
            el.scrollTo({{top: {target}, behavior: "instant"}});
        }} catch (_e) {{}}
        </script>""",
        unsafe_allow_javascript=True,
    )


def render_source(source, turn_id):
    label = source["source_ref"]
    st.write(f'{label} · {source["title"]}')
    detail = [source["year"], source["venue"]]
    st.caption(" · ".join(str(part) for part in detail if part))
    if source["excerpt"]:
        st.text(source["excerpt"])
    if review := source.get("review"):
        from research_atlas.reviewed import LABELS
        st.caption(LABELS[review["ai_status"]] + " · Chưa có xác nhận độc lập của con người")
        if review.get("context_quote"):
            st.caption("Đoạn bổ sung trong thân bài · " + review["context_section"] + " · Cùng nhắc hai thực thể")
            st.text(review["context_quote"])
        link = review.get("context_link") or review.get("fulltext_url")
        if link:
            st.link_button("Mở đoạn trong bài" if review.get("context_link") else "Mở toàn văn",
                           link, key=f"v2_context_{turn_id}_{label}")
    from research_atlas.verification import documents
    doc = documents().get(source.get("paper_id"))
    if doc and doc["keywords"]:
        st.caption("Từ khóa tác giả · " + ", ".join(doc["keywords"]))
    if doc and not (review and (review.get("context_link") or review.get("fulltext_url"))):
        st.link_button("Mở toàn văn " + doc["format"].upper(), doc["url"], key=f"ra_doc_{turn_id}_{label}")
    if source["url"]:
        st.link_button(f"Mở bài {label}", source["url"], key=f"v2_source_{turn_id}_{label}")


def render_graph(graph, sources, *, basis=(), height=585):
    document = graph_html(graph, sources, basis=basis)
    st.iframe(document, height=height, tab_index=0, alt=f"Đồ thị con {graph.label}")


def render_proof(proof):
    label = PROOF_LABELS[proof["kind"]]
    if proof["kind"] in {"topic","semantic"}:
        field = "Tiêu đề" if proof["field"] == "title" else "Tóm tắt"
        st.caption(f'{field} · Khớp “{proof["match"]}”')
        if proof["kind"] == "semantic":
            st.caption(f'Vị trí ký tự [{proof["match_start"]}, {proof["match_end"]}) · ứng viên chưa duyệt')
        st.html(f'<blockquote>{escape(proof["text"])}</blockquote>')
    else:
        st.caption(f'{label} · {proof["text"]}')
        st.caption(f'{proof["field"]} · {proof["record_id"]}')


def render_ranking(comparison, corpus, turn_id):
    standings = comparison["standings"]
    topic = comparison["topic"]
    papers = {}
    for row in standings:
        for pid in row["paper_ids"]:
            p = corpus.papers[pid]
            papers[pid] = {"paper_id": pid, "title": p["title"], "year": p["year"],
                           "venue": p["venue"], "url": evidence_link(p)}
    with st.expander(f"Kiểm chứng · {len(papers)} bài", expanded=True):
        diagram, steps, sources = st.tabs(["Đồ thị con", "Đường suy luận", "Bài báo"])
        with diagram:
            st.caption(f'Mỗi vùng nền là một cộng đồng tác giả; các nút bên trong là những tác giả có nhiều bài nhất '
                       f'trong cộng đồng, đường mảnh nối các cặp đã đồng tác giả. Cạnh nối lên chủ đề ghi số bài '
                       f'trong cụm{" gắn " + topic if topic else ""}; đang vẽ {min(3, len(standings))} cụm dẫn đầu, '
                       'bấm cạnh để xem bài được tính.')
            render_graph(ranking_graph(comparison, corpus), [], basis=papers.values(), height=780)
        with steps:
            doc_count = f'{comparison["eligible_papers"]:,}'.replace(",", ".")
            st.markdown(f"1. Dùng các cạnh đồng tác giả có bài hỗ trợ trong **{doc_count} bài** để phân cụm Louvain.")
            st.markdown(f'2. Với mỗi cụm, đếm một lần mỗi bài{" gắn " + topic if topic else ""} có '
                        "ít nhất một cặp đồng tác giả thuộc cùng cụm.")
            st.markdown(f'3. Xếp {comparison["matching_groups"]} cụm đủ điều kiện theo số bài giảm dần.')
            st.dataframe([{"Cụm đại diện": r["label"], "Số bài trong cụm": r["n_papers"]}
                          for r in standings], hide_index=True)
        with sources:
            selected = st.selectbox("Cụm", range(len(standings)), key=f"v2_rank_group_{turn_id}",
                                    format_func=lambda i: f'{standings[i]["label"]} · {standings[i]["n_papers"]} bài')
            rows = []
            for pid in standings[selected]["paper_ids"]:
                p = papers[pid]
                row = {"Bài báo": p["title"], "Năm": p["year"], "Nguồn": p["url"]}
                if topic:
                    row["Cụm từ khớp"] = corpus.topic_evidence[pid, topic]["quote"]
                rows.append(row)
            order = ["Bài báo", "Năm", "Cụm từ khớp", "Nguồn"] if topic else ["Bài báo", "Năm", "Nguồn"]
            st.dataframe(rows, column_order=order, hide_index=True,
                         column_config={"Bài báo": st.column_config.TextColumn(width="large"),
                                        "Nguồn": st.column_config.LinkColumn(display_text="Mở bài", width="small"),
                                        "Năm": st.column_config.NumberColumn(format="%d", width="small")})


def papers_for_set(result, turn_id, corpus):
    from research_atlas.verification import documents
    sets = result["paper_sets"]
    index = 0
    if len(sets) > 1:
        index = st.selectbox("Danh sách cần xem", range(len(sets)), key=f"v2_count_set_{turn_id}",
                             format_func=lambda i: f'{sets[i]["label"].rsplit(" · ", 1)[0]} · {len(sets[i]["paper_ids"])} bài')
    ids = sets[index]["paper_ids"]
    if not ids:
        st.caption("Danh sách có 0 bài.")
        return
    authors = result.get("context", {}).get("authors", [])
    topic = result.get("context", {}).get("topic")
    if result.get("intent") == "topic_ranking":
        topic = sets[index]["label"]
    rows = []
    for pid in ids:
        paper = corpus.papers[pid]
        row = {"Nguồn": evidence_link(paper), "Bài báo": paper["title"], "Năm": paper["year"], "Hội nghị": paper["venue"],
               "Paper ID": pid}
        if doc := documents().get(pid):
            row["Nguồn"] = doc["url"]
        if result["intent"] == "pair_papers":
            row["Hai tác giả trên bài"] = " · ".join(corpus.names[a] for a in authors if a in corpus.byline[pid])
        if topic and (evidence := corpus.topic_evidence.get((pid, topic))):
            row["Cụm từ khớp"] = evidence["quote"]
        rows.append(row)
    visible = ["Bài báo", "Năm", "Hội nghị", *(["Hai tác giả trên bài"] if result["intent"] == "pair_papers" else []),
               *(["Cụm từ khớp"] if topic else []), "Nguồn"]
    st.dataframe(rows, column_order=visible, hide_index=True,
                 column_config={"Bài báo": st.column_config.TextColumn(width="large"),
                                "Nguồn": st.column_config.LinkColumn(display_text="Mở bài", width="small"),
                                "Năm": st.column_config.NumberColumn(format="%d", width="small")})


def render_count(result, turn_id, corpus):
    pair = result["intent"] == "pair_papers" and bool(result["sources"])
    total = len({pid for item in result["paper_sets"] for pid in item["paper_ids"]})
    with st.expander(f"Kiểm chứng · {total} bài" if total else "Kiểm chứng", expanded=True):
        fallback = None if pair else reasoning_graph(result, corpus)[0]
        if pair:
            diagram_tab, steps_tab, papers_tab = st.tabs(["Đồ thị con", "Đường suy luận", "Bài báo"])
            with diagram_tab:
                ids = result["paper_sets"][0]["paper_ids"]
                basis = [{"paper_id": p, **{key: corpus.papers[p][key] for key in ("title", "year", "venue")},
                          "url": evidence_link(corpus.papers[p])} for p in ids]
                st.caption("Bấm cạnh đồng tác giả để xem tất cả bài chung. Hai cạnh Viết bài minh họa cách kiểm một bài.")
                render_graph(pair_papers_graph(result, corpus), result["sources"], basis=basis)
        elif fallback is not None:
            diagram_tab, steps_tab, papers_tab = st.tabs(["Đồ thị con", "Đường suy luận", "Bài báo"])
            with diagram_tab:
                st.caption("Sơ đồ minh họa bằng các bài có nguồn. Xem cách đếm ở Đường suy luận và danh sách đầy đủ ở Bài báo.")
                render_graph(fallback, result["sources"])
        else:
            steps_tab, papers_tab = st.tabs(["Đường suy luận", "Bài báo"])
        with steps_tab:
            for number, step in enumerate(result["count_steps"], 1):
                st.write(f"{number}. {step}")
            filters = result.get("filters", {})
            scope = [f'Từ năm {filters["from_year"]}' if filters.get("from_year") else None,
                     f'Đến năm {filters["to_year"]}' if filters.get("to_year") else None, filters.get("venue")]
            if any(scope):
                st.caption(" · ".join(filter(None, scope)))
            for item in result["paper_sets"]:
                st.caption(f'{item["label"].rsplit(" · ", 1)[0]} · {len(item["paper_ids"])} bài')
        with papers_tab:
            papers_for_set(result, turn_id, corpus)


def render_verification(result, turn_id, sources, graphs, corpus, index=0):
    """Reasoning steps and source papers; the graph itself is drawn inline above the expander."""
    if not graphs:
        for source in sources:
            render_source(source, turn_id)
        return

    graph = graphs[index]
    steps_tab, sources_tab = st.tabs(["Đường suy luận", "Bài báo"])
    with steps_tab:
        selected_edges = [edge for edge in graph.edges if edge["step"]]
        steps = sorted({edge["step"] for edge in selected_edges})
        noun = "cạnh đồng tác giả" if result["path"] else ("cạnh trích dẫn" if result.get("citation_evidence") else "bước")
        st.markdown(f"**{len(steps)} {noun}**")
        source_lookup = {s["source_ref"]: s for s in [*sources, *graph.sources]}
        for step in steps:
            st.markdown(f"**Bước {step}**")
            for edge in (e for e in selected_edges if e["step"] == step):
                left = graph.nodes[edge["from"]]["label"]
                right = graph.nodes[edge["to"]]["label"]
                arrow = "→" if edge["directed"] else "↔"
                relationship = f'{edge["id"]} · {left} {arrow} {right}'
                st.html(f'<div class="v2-turn">{escape(relationship)}</div>')
                st.caption(f'{edge["label"]}. {edge["detail"]}')
                for proof in edge.get("proofs", []):
                    render_proof(proof)
                source = source_lookup.get(edge.get("source_ref"))      # edges such as BASED_IN have no single proving paper
                if source and source["url"]:
                    st.link_button(f'Mở bài {edge["source_ref"]}', source["url"], key=f'v2_step_{turn_id}_{edge["id"]}')
                for pid in edge.get("paper_ids", [])[:5]:
                    paper = corpus.papers.get(pid)
                    if paper and pid != edge.get("paper_id"):
                        st.caption(f'Bài: {paper["title"]} ({paper["year"]})')
    with sources_tab:
        basis = result.get("paper_basis", [])
        if result.get("paper_sets"):
            papers_for_set(result, turn_id, corpus)
        elif len(basis) > len(result["sources"]):
            st.caption(f'Toàn bộ {len(basis)} bài dùng để tính số bài của nhóm')
            st.dataframe([{"Bài báo": s["title"], "Năm": s["year"], "Nguồn": s["url"]} for s in basis],
                         column_config={"Bài báo": st.column_config.TextColumn(width="large"),
                                        "Nguồn": st.column_config.LinkColumn(display_text="Mở bài", width="small"),
                                        "Năm": st.column_config.NumberColumn(format="%d", width="small")}, hide_index=True)
        else:
            for source in sources:
                render_source(source, turn_id)


def render_collaboration_profile(profiles, turn_id, corpus):
    with st.expander(f"Kiểm chứng · {len(profiles)} bài", expanded=True):
        index = 0
        if len(profiles) > 1:
            index = st.selectbox("Bài cần kiểm", range(len(profiles)), key=f"v2_profile_paper_{turn_id}",
                                 format_func=lambda i: profiles[i]["paper"]["title"])
        profile = profiles[index]
        paper = {**profile["paper"], "source_ref": profile["paper"].get("source_ref", f"B{index + 1}")}
        pid = paper["paper_id"]
        profile = {**profile, "paper": paper}
        graph_tab, steps_tab, papers_tab = st.tabs(["Đồ thị con", "Đường suy luận", "Bài báo"])
        with graph_tab:
            options = profile["topics"]
            topic = options[0] if options else None
            if len(options) > 1:
                pick = st.selectbox("Chủ đề trên sơ đồ", range(len(options)),
                                    key=f"v2_profile_topic_{turn_id}_{index}", format_func=lambda i: options[i]["name"])
                topic = options[pick]
            if any(len(author["organizations"]) > 1 for author in profile["authors"]):
                st.caption("Sơ đồ hiện một cơ quan cho mỗi tác giả. Xem toàn bộ cơ quan trong Đường suy luận.")
            render_graph(collaboration_profile_graph(profile, topic, corpus), [paper])
        with steps_tab:
            a, b = profile["authors"]
            st.markdown("**Bước 1 · Xác nhận bài chung**")
            st.write(f'{a["name"]} và {b["name"]} cùng có tên trên bài «{paper["title"]}» [{paper["source_ref"]}].')
            for author in profile["authors"]:
                render_proof(authorship_proof(corpus, pid, author["id"]))
            st.markdown("**Bước 2 · Đọc cơ quan của từng tác giả trên bài**")
            for author in profile["authors"]:
                for org in author["organizations"]:
                    render_proof(authorship_proof(corpus, pid, author["id"], org["id"]))
                if not author["organizations"]:
                    st.caption(f'{author["name"]} · Chưa có dữ liệu cơ quan trên bài.')
            st.markdown("**Bước 3 · Kiểm nhãn chủ đề trên bài**")
            for topic in profile["topics"]:
                st.write(topic["name"])
                render_proof(topic_proof(corpus, pid, topic["name"]))
            if not profile["topics"]:
                st.caption("Bài này chưa có nhãn chủ đề trong đồ thị.")
            if paper["url"]:
                st.link_button(f'Mở bài [{paper["source_ref"]}] làm căn cứ cho các bước', paper["url"],
                               key=f"v2_profile_source_{turn_id}")
        with papers_tab:
            rows = []
            for record in profiles:
                source = record["paper"]
                rows.append({"Nguồn": source["url"], "Bài báo": source["title"], "Năm": source["year"],
                             "Chủ đề": ", ".join(t["name"] for t in record["topics"])})
            st.dataframe(rows, column_order=["Bài báo", "Năm", "Chủ đề", "Nguồn"], hide_index=True,
                         column_config={"Bài báo": st.column_config.TextColumn(width="large"),
                                        "Nguồn": st.column_config.LinkColumn(display_text="Mở bài", width="small"),
                                        "Năm": st.column_config.NumberColumn(format="%d", width="small")})


def _provenance_line(result, slm_selected):
    mode = result.get("mode", "deterministic")
    if mode in {"planner_corrected", "offline_plan"}:
        source = "Đồ thị đã sửa kế hoạch Qwen theo điều kiện câu hỏi" if mode == "planner_corrected" else "Kế hoạch ngoại tuyến"
        return source + " · " + result["plan"]["summary"]
    if mode in {"qwen_plan", "planner_fallback"}:
        plan = result.get("plan", {})
        source = (f'{plan.get("model", "Qwen")} lập kế hoạch' if mode == "qwen_plan"
                  else "Dự phòng ngoại tuyến · mô hình không khả dụng hoặc kế hoạch chưa hợp lệ")
        return " · ".join(filter(None, (source, plan.get("summary"))))
    if mode == "local_qwen":
        used = (result.get("model_usage") or {}).get("model") or "Model"
        engine = used
    elif mode == "fallback":
        engine = "Bằng chứng trực tiếp (model không phản hồi hợp lệ)"
    elif slm_selected:
        engine = "Tra cứu đồ thị trực tiếp (số liệu khóa từ đồ thị)"
    else:
        engine = "Bằng chứng trực tiếp"
    return engine


def render(result, turn_id, corpus, *, slm_selected=False, container_key=None, question=None, graph_slot=None, graph_shown=True):
    with st.container(key=container_key):
        reply = result.get("answer_summary") or result.get("answer") or "Chưa đủ dữ liệu để trả lời câu hỏi này."
        sources = list(result["sources"])
        if result.get("anchor"):
            sources.append(result["anchor"])
        links = {f'[{s["source_ref"]}]': f'<a class="v2-ref" href="{escape(s["url"], quote=True)}" '
                 f'target="_blank" rel="noopener noreferrer" title="{escape(s["title"], quote=True)}">[{s["source_ref"]}]</a>'
                 for s in sources if s.get("source_ref") and s.get("url")}

        def cited(text):
            content = escape(text)
            content = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", content)
            return re.sub(r"\[(?:S\d+|Gốc)\]", lambda match: links.get(match[0], match[0]), content)

        paragraphs = []
        for block in reply.split("\n\n"):
            if block.startswith("- "):
                items = "".join(f"<li>{cited(line.removeprefix('- '))}</li>" for line in block.splitlines())
                paragraphs.append(f"<ul>{items}</ul>")
            else:
                paragraphs.append(f'<div class="v2-turn">{cited(block)}</div>')
        st.html("".join(paragraphs))

        if table := result.get("table"):
            st.dataframe(table["rows"], hide_index=True)

        st.html(f'<div class="ra-chat-meta">{escape(_provenance_line(result, slm_selected))}</div>')

        if ranking := result.get("rank_comparison"):
            render_ranking(ranking, corpus, turn_id)
            return
        if profiles := result.get("joint_profiles"):
            render_collaboration_profile(profiles, turn_id, corpus)
            return
        if roster := result.get("member_roster"):
            with st.expander(f"Danh sách {len(roster)} thành viên"):
                st.dataframe(roster, hide_index=True)
        if result["choices"]:
            author_choices = [choice for choice in result["choices"] if choice["kind"] == "author"]
            target_q = question or st.session_state.get("v2_last_question")
            if author_choices and target_q:
                st.caption("Chọn đúng tác giả bên dưới để trả lời ngay (hoặc chọn trong Cài đặt chatbot):")
                cols = st.columns(min(2 if any(o.get("papers") for o in author_choices) else 3, len(author_choices)))
                for idx, option in enumerate(author_choices[:6]):
                    papers_n = option.get("papers")
                    coauth_n = option.get("coauthors")
                    if coauth_n:
                        meta = f"{papers_n} bài · {coauth_n} cộng tác"
                    elif papers_n:
                        meta = f"{papers_n} bài · chưa có cạnh chung"
                    else:
                        meta = option["id"].rsplit(":", 1)[-1][-6:]
                    if option.get("identifier"):
                        meta += " · " + option["identifier"]
                    if cols[idx % len(cols)].button(f'{option["label"]} · {meta}',
                                                     key=f"v2_pick_{turn_id}_{idx}", width="stretch",
                                                     help=f'Mã thực thể: {option["id"]}'):
                        st.session_state["v2_disambiguate"] = {"question": target_q, "authors": [option["id"]]}
                        st.rerun()
            else:
                for option in result["choices"][:8]:
                    st.caption(f'{option["label"]} · {option["id"]}')
        graphs = evidence_graphs(result, corpus)
        if result.get("paper_sets") and not graphs:
            render_count(result, turn_id, corpus)
            return
        if not result["sources"]:
            for step in result.get("trace", []) if result.get("metrics") else []:
                st.caption(step)
            return
        from_neo4j, generated = False, False
        if not graphs and result.get("intent") != "semantic_pair":
            fallback, from_neo4j = reasoning_graph(result, corpus)
            if fallback is not None:
                graphs, generated = [fallback], True
        source_count = len(result.get("paper_basis") or sources)
        heading = f"Kiểm chứng · {source_count} bài" if graphs else f"Kiểm chứng · {source_count} nguồn"
        index = 0
        if graphs:
            if len(graphs) > 1:
                index = st.selectbox("Kết luận cần kiểm", range(len(graphs)), key=f"v2_proof_{turn_id}",
                                     format_func=lambda i: f"{i + 1}. {graphs[i].label}")
            origin = ("đường đi trên đồ thị Focus3155" if result.get("basis")=="relation_graph"
                      else "hai cụm từ trong cùng câu, chưa xác nhận quan hệ" if result.get("basis")=="crf_sentence"
                      else "đối chiếu tóm tắt, chưa có cạnh ứng dụng" if result.get("task_paths")
                      else "ứng viên CRF và Qwen chưa duyệt" if result.get("semantic_paths") else "truy vấn từ Neo4j" if from_neo4j
                      else "dựng từ bản dữ liệu cục bộ" if generated
                      else "kiểm chứng từ dữ liệu gốc")
            st.caption(f"Đồ thị dẫn chứng · {origin} · chọn nút hoặc cạnh trên sơ đồ. Nét liền thuộc đường kiểm chứng; "
                       "nét đứt là quan hệ bổ sung.")
            height = min(840, max(470, 340 + 11 * len(graphs[index].nodes))) if graphs[index].layout == "force" else 585
            if graph_slot is None:                                   # no side panel: draw the graph under the answer
                render_graph(graphs[index], sources, height=max(height, 680))
            elif graph_shown:                                        # the selected turn's graph lives in the right-hand panel
                with graph_slot:
                    render_graph(graphs[index], sources, height=820)
            elif st.button("Xem đồ thị", key=f"v2_show_graph_{turn_id}", help="Hiện đồ thị suy luận của câu này ở khung bên phải"):
                st.session_state["v2_graph_turn"] = turn_id
                st.rerun()
        with st.expander(heading):
            render_verification(result, turn_id, sources, graphs, corpus, index)


def sidebar_sessions():
    """ChatGPT-style conversation list under the page menu (only on the GraphRAG page)."""
    store = session_store()
    active_id = st.session_state.get("v2_active_session")
    if active_id and store.get(active_id) is None:
        _new_session_state()
        active_id = None

    def _open(sid):
        st.session_state["v2_active_session"] = sid
        st.session_state["author_picker_revision"] = st.session_state.get("author_picker_revision", 0) + 1
        st.session_state.pop("v2_last_question", None)

    st.divider()
    if st.button("＋ Cuộc trò chuyện mới", key="v2_new_session", width="stretch",
                 type="primary" if active_id is None else "secondary"):
        _new_session_state()
        st.rerun()
    sessions = store.list()
    if not sessions:
        st.caption("Chưa có cuộc trò chuyện nào. Câu hỏi đầu tiên sẽ tạo một phiên mới.")
        return
    st.caption("Gần đây")
    with st.container(key="v2_session_list"):
        for item in sessions:
            sid = item["id"]
            row_title, row_menu = st.columns([5, 1.2], vertical_alignment="center", gap="xxsmall")
            row_title.button(item["title"], key=f"v2_open_{sid}", width="stretch",
                             type="primary" if sid == active_id else "tertiary",
                             help=f"{len(item['turns'])} lượt · {item['updated'][:16].replace('T', ' ')} UTC",
                             on_click=_open, args=(sid,))
            with row_menu.popover("⋯", width="stretch"):
                new_title = st.text_input("Tên phiên", value=item["title"], max_chars=80, key=f"v2_rename_{sid}")
                if st.button("Đổi tên", key=f"v2_do_rename_{sid}", width="stretch"):
                    if new_title.strip():
                        store.rename(sid, new_title)
                        st.rerun()
                    else:
                        st.warning("Tên phiên không được để trống.")
                if st.button("Xóa nội dung", key=f"v2_do_clear_{sid}", width="stretch"):
                    store.clear_turns(sid)
                    st.session_state.pop("v2_last_question", None)
                    st.rerun()
                confirm = st.checkbox("Xác nhận xóa phiên", key=f"v2_confirm_delete_{sid}")
                if st.button("Xóa phiên", key=f"v2_do_delete_{sid}", disabled=not confirm, type="primary",
                             width="stretch"):
                    store.delete(sid)
                    if sid == active_id:
                        _new_session_state()
                    st.rerun()


def chat_page():
    store = session_store()
    active_id = st.session_state.get("v2_active_session")
    if active_id and store.get(active_id) is None:  # deleted elsewhere (another tab)
        _new_session_state()
        active_id = None
    revision = st.session_state.setdefault("author_picker_revision", 0)

    current_session = store.get(active_id)
    history = current_session["turns"] if current_session else []
    # The reasoning agent needs a model that is actually available: prefer the hosted 9B when its key exists.
    st.session_state.setdefault("_answer_mode", MODE_OFFLINE if os.getenv("RA_OFFLINE") == "1" else (MODE_CLOUD if cloud_key_configured() else MODE_LOCAL))
    st.session_state.setdefault("v2_cloud_model", "qwen/qwen3.5-9b" if "qwen/qwen3.5-9b" in selectable_openrouter_models()
                                else selectable_openrouter_models()[0])
    st.session_state.setdefault("v2_answer_mode", st.session_state["_answer_mode"])

    mode_preview = st.session_state["v2_answer_mode"]
    local_name = st.session_state.get("v2_local_model", LOCAL_CHOICES[0])
    cloud_name = st.session_state.get("v2_cloud_model", selectable_openrouter_models()[0])
    if mode_preview == MODE_OFFLINE:
        status_text = "Tra cứu trực tiếp trên 3.155 bài · không dùng API"
    elif mode_preview == MODE_CLOUD:
        status_text = cloud_name
    else:
        running, installed = ollama_ready()
        ready = running and any(m == local_name or m.startswith(local_name + ":") for m in installed)
        status_text = local_name if ready else f"{local_name} · chưa sẵn sàng"

    left_bar, right_bar = st.columns([3, 2], vertical_alignment="center")
    left_bar.caption(status_text)
    with right_bar:
        with st.container(key="v2_chat_controls", horizontal=True, horizontal_alignment="right"):
            settings = st.popover("Cài đặt chatbot")

    with settings:
        mode = st.radio("Chạy bằng", [MODE_OFFLINE, MODE_LOCAL, MODE_CLOUD], key="v2_answer_mode", horizontal=True)
        local_name, cloud_name = local_name, cloud_name
        if mode == MODE_LOCAL:
            local_name = st.selectbox("Model", LOCAL_CHOICES, key="v2_local_model")
            st.caption("Qwen lập kế hoạch cho câu hỏi theo bài toán hoặc phương pháp. Đồ thị kiểm từng bước và tự chuyển sang tra cứu ngoại tuyến khi cần.")
        elif mode == MODE_CLOUD:
            cloud_name = st.selectbox("Model", selectable_openrouter_models(), key="v2_cloud_model")
            if not cloud_key_configured():
                st.warning("Thiếu OPENROUTER_API_KEY trong .env")
        st.session_state["_answer_mode"] = mode
        dense_search, text_rank = mode != MODE_OFFLINE, "hybrid"
        if dense_search and not dense_index_revision() and st.button("Dựng chỉ mục vector"):
            ensure_dense_index()
        index_revision = dense_index_revision()
        chat = load_chat(dense_search, text_rank, index_revision, engine_revision())
        st.divider()
        st.markdown("**Khóa tác giả khi trùng tên** *(tùy chọn)*")
        st.caption("Chỉ dùng khi nhiều tác giả trùng tên (ví dụ Wei Wang, Yu Chen) để ghim đúng hồ sơ ID cho lượt hỏi tiếp theo.")
        query = st.text_input("Tìm tên tác giả", key="v2_author_query", placeholder="Nhập ít nhất 2 ký tự…")
        matches = dict(chat.search_entities(query, "author"))
        if matches:
            picked = st.multiselect(
                "Chọn tác giả ghim cho lượt hỏi tiếp theo", options=list(matches), max_selections=2,
                placeholder="Chọn tối đa 2 tác giả…", select_all=False,
                format_func=lambda i: f"{matches[i]} · {i}", key=f"author_picker_{revision}",
            )
        else:
            picked = []
            st.caption("Không tìm thấy tác giả khớp." if len(query.strip()) >= 2 else "Nhập tối thiểu 2 ký tự để lọc danh sách tác giả.")

    chip_prompt = st.session_state.pop("v2_chip_prompt", None)
    disambig = st.session_state.pop("v2_disambiguate", None)
    if not history and not chip_prompt and not disambig:
        with st.container(key="v2_chat_welcome"):
            st.subheader("Hỏi đáp dựa trên bằng chứng đồ thị")
            st.caption("Chọn nhanh một câu hỏi mẫu hoặc nhập câu hỏi bên dưới trên 3.155 bài báo Data Mining & Big Data.")
        row1, row2 = st.columns(3), st.columns(3)
        for idx, (label, sample_q) in enumerate(QUICK_PROMPTS):
            col = (row1 if idx < 3 else row2)[idx % 3]
            if col.button(label, key=f"v2_chip_{idx}", width="stretch", help=sample_q):
                st.session_state["v2_chip_prompt"] = sample_q
                st.rerun()
        st.caption("Bạn cũng có thể hỏi “Bài nào dùng MobileNet-v2 trên bộ dữ liệu ImageNet?” "
                   "Các liên kết phương pháp với dữ liệu hoặc bài toán là ứng viên chưa chấm tay.")

    prompt_box = st.chat_input("Hỏi về bài báo, phương pháp, tác giả, PageRank hoặc xu hướng…",
                               max_chars=1200, key="v2_question")
    submitted = (disambig["question"] if disambig else None) or prompt_box or chip_prompt
    effective_authors = disambig["authors"] if disambig else picked
    slm_selected = mode != MODE_OFFLINE
    turn_total = len(history) + (1 if submitted else 0)

    chat_col, graph_col, shown = st.container(), None, -1          # one column like other chat apps: the graph sits under its answer
    with chat_col, st.container(key="v2_dialogue"):
        for index, turn in enumerate(history):
            with st.chat_message("user"):
                st.html(f'<div class="v2-turn">{escape(turn["question"])}</div>')
            is_latest = index == turn_total - 1
            ckey = f"v2_turn_latest_{index}" if is_latest else f"v2_turn_{index}_old_{turn_total}"
            with st.chat_message("assistant"):
                render(turn["result"], index, chat.data, slm_selected=turn.get("slm_selected", False),
                       container_key=ckey, question=turn["question"],
                       graph_slot=graph_col, graph_shown=(index == shown))
        if submitted:
            st.session_state["v2_last_question"] = submitted
            with st.chat_message("user"):
                st.html(f'<div class="v2-turn">{escape(submitted)}</div>')
            previous = history[-1]["result"] if history else None
            with st.chat_message("assistant"):
                with st.spinner("Đang truy xuất đồ thị và tổng hợp câu trả lời…"):
                    slm = None
                    if mode == MODE_LOCAL:
                        slm = local_model(local_name)
                    elif mode == MODE_CLOUD:
                        try:
                            slm = cloud_model(cloud_name)
                        except SLMError:
                            slm = None
                    result = chat.answer(submitted, slm=slm, selection={"authors": effective_authors}, previous=previous)
                new_index = len(history)
                render(result, new_index, chat.data, slm_selected=slm_selected,
                       container_key=f"v2_turn_latest_{new_index}", question=submitted,
                       graph_slot=graph_col, graph_shown=True)
            created = active_id is None
            if created:
                active_id = store.create()["id"]
                st.session_state["v2_active_session"] = active_id
            store.append_turn(active_id, {"question": submitted, "result": result, "slm_selected": slm_selected})
            if picked:
                st.session_state.author_picker_revision += 1
            if created:
                st.session_state["v2_scroll_bottom"] = True
                st.rerun()  # redraw the picker with the new session; the turn is re-rendered from the saved history
            _scroll_main("bottom")
    if st.session_state.pop("v2_scroll_bottom", False):
        _scroll_main("bottom")


def main():
    st.html(APP_STYLE)
    with st.sidebar:
        st.html(
            '<div class="ra-brand"><h2>Research Atlas</h2>'
            '<p>Phân tích mạng xã hội học thuật &amp; GraphRAG</p></div>'
        )
        page = st.radio("Khám phá", PAGES, horizontal=False, label_visibility="collapsed",
                        key="v2_page", bind="query-params")
        if page == "Hỏi đáp GraphRAG":
            sidebar_sessions()
    st.html(
        f'<div class="ra-header"><h1>{escape(page)}</h1>'
        f'<span>{escape(PAGE_SUBTITLES[page])}</span></div>'
    )
    if os.getenv("RA_OFFLINE") != "1":
        warm_up()
    previous_page = st.session_state.get("_last_page")
    st.session_state["_last_page"] = page

    try:
        corpus = load_corpus()
    except (OSError, ValueError) as exc:
        st.error("Chưa đọc được tập 3.155 bài. Tạo lại bản xuất từ snapshot đã kiểm.")
        st.code("streamlit run app.py")
        st.caption(str(exc))
        st.stop()

    if previous_page is not None and previous_page != page:
        _scroll_main("top")

    if page == "Hỏi đáp GraphRAG":
        chat_page()
        return

    if page == "Mạng xã hội":
        summary, pagerank = load_network()
        show_network(corpus, summary, pagerank)
        return

    # Persist venue, period and forecast method across pages even when widgets unmount on Chat/SNA.
    st.session_state.setdefault("_venue", VENUES[0])
    st.session_state.setdefault("_period", PERIOD_ENDS[-1])
    st.session_state.setdefault("_forecast_method", "Tín hiệu đồ thị")
    st.session_state.setdefault("v2_venue", st.session_state["_venue"])
    if page != "Dự báo":
        st.session_state.setdefault("v2_period", st.session_state["_period"])
    else:
        st.session_state.setdefault("v2_forecast_method", st.session_state["_forecast_method"])

    with st.container(key="v2_scope_bar", border=True):
        left, right = st.columns([1, 2], vertical_alignment="bottom")
        venue = left.selectbox("Hội nghị", VENUES, key="v2_venue")
        st.session_state["_venue"] = venue
        if page == "Dự báo":
            method = right.radio("Phương pháp dự báo", ["Tín hiệu đồ thị", "Theo tỷ trọng"],
                                 horizontal=True, key="v2_forecast_method")
            st.session_state["_forecast_method"] = method
        else:
            end_year = right.selectbox("Hai kỳ so sánh", PERIOD_ENDS[::-1], key="v2_period",
                                       format_func=lambda year: f"{year - 3}–{year - 2} → {year - 1}–{year}")
            st.session_state["_period"] = end_year

    if page == "Dự báo":
        try:
            if method == "Tín hiệu đồ thị":
                history, actual, signals, check = load_graph_forecast(venue)
                show_graph_forecast(corpus, venue, history, actual, signals, check)
            else:
                history, actual, check = load_forecast(venue)
                show_forecast(corpus, venue, history, actual, check)
        except ValueError as exc:
            st.warning(str(exc))
        return

    view = load_analysis(venue, end_year)
    if page == "Xu hướng":
        show_trends(corpus, view, venue)
    else:
        show_groups(corpus, view, venue)


main()
