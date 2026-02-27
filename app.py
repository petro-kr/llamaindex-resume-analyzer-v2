import streamlit as st
from ingestion.pipeline import run_pipeline, extract_candidate_info, summarize_experience

st.set_page_config(page_title="Resume Screening App with LlamaIndex", layout="wide")

# Custom CSS
st.markdown(
    """
<style>
.candidate-card {
    border: 1px solid #ddd;
    padding: 15px;
    margin: 10px 0;
    border-radius: 8px;
    background: #f9f9f9;
}
.resume-header {
    color: #1f77b4;
    font-size: 18px;
    font-weight: bold;
}
</style>
""",
    unsafe_allow_html=True,
)

# Counter for force reindex
if "rebuild_counter" not in st.session_state:
    st.session_state["rebuild_counter"] = 0


@st.cache_resource
def load_index(revision: int = 0):
    """Load or reuse the index. Force reindex if revision > 0."""
    st.info("⏳ Loading index and resumes (first run may take several minutes)…")
    force = revision > 0
    return run_pipeline(force_reindex=force)


# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔄 Rebuild index (full reindex)"):
        st.session_state["rebuild_counter"] += 1
        st.rerun()

# ---------------------------
# Main load
# ---------------------------
index, documents = load_index(st.session_state["rebuild_counter"])
engine = index.as_query_engine()

st.title("📄 Resume Screening App powered by LlamaIndex")
st.markdown("---")

tab1, tab2 = st.tabs(["🔍 Search Resumes", "👥 Browse Candidates"])

# ============================================================
# TAB 1 — Search
# ============================================================
with tab1:
    st.subheader("Search in resume embeddings")

    query = st.text_input(
        "Enter search query:",
        placeholder="e.g. Senior Python developer with ML experience",
    )

    if query:
        try:
            response = engine.query(query)

            st.markdown("### Answer")
            try:
                st.write(response.response)
            except Exception:
                st.write(str(response))

            # Sources
            try:
                nodes = response.source_nodes or []
            except Exception:
                nodes = []

            if nodes:
                with st.expander(f"📚 Retrieved chunks ({len(nodes)})"):
                    for i, node in enumerate(nodes, 1):
                        try:
                            score = node.score
                        except Exception:
                            score = None

                        score_str = f"{score:.4f}" if isinstance(score, float) else "N/A"

                        meta = node.metadata or {}
                        source_name = (
                            meta.get("file_name")
                            or meta.get("source")
                            or meta.get("document_id")
                            or "Unknown"
                        )

                        text_fragment = node.text or ""

                        st.markdown(f"**Source {i}** — Score `{score_str}` — File: `{source_name}`")
                        st.markdown("> " + (text_fragment[:500] + "..." if len(text_fragment) > 500 else text_fragment))
                        st.divider()

        except Exception as e:
            st.error(f"Error executing query: {str(e)}")

# ============================================================
# TAB 2 — Browse
# ============================================================
with tab2:
    st.subheader("Browse all candidates")

    if not documents:
        st.warning("No resumes found in data/resumes/")
    else:
        st.info(f"Total resumes loaded: {len(documents)}")

        for idx, doc in enumerate(documents, 1):
            text = doc.text or ""
            meta = doc.metadata or {}

            candidate_id = (
                meta.get("file_name")
                or meta.get("file_path")
                or meta.get("source")
                or meta.get("document_id")
                or f"Candidate_{idx}"
            )

            with st.expander(f"👤 Candidate #{idx} — {candidate_id}", expanded=False):
                col1, col2 = st.columns(2)

                # Candidate Info
                with col1:
                    st.markdown("### 🧑 Candidate Information")
                    try:
                        info = extract_candidate_info(text)
                        st.info(info)
                    except Exception as e:
                        st.warning(f"Could not extract info: {str(e)}")

                # Summary
                with col2:
                    st.markdown("### ⭐ Professional Summary")
                    try:
                        summary = summarize_experience(text)
                        st.success(summary)
                    except Exception as e:
                        st.warning(f"Could not generate summary: {str(e)}")

                # Preview
                st.markdown("### 📝 Resume Preview")
                preview_text = text[:1000] + "..." if len(text) > 1000 else text
                st.text_area("Content:", value=preview_text, height=200, disabled=True)

st.markdown("---")
st.caption("Powered by LlamaIndex • OpenAI Embeddings • ChromaDB")