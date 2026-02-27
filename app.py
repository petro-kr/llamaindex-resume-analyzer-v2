import streamlit as st
from ingestion.pipeline import run_pipeline, extract_candidate_info, summarize_experience

st.set_page_config(page_title="Resume Screening App with LlamaIndex", layout="wide")

# CSS for cards and headers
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

# Keep a counter to control when cache should be invalidated for forced reindexing
if "rebuild_counter" not in st.session_state:
    st.session_state["rebuild_counter"] = 0


@st.cache_resource
def load_index(revision: int = 0):
    """
    Load (or reuse) the vector store index and cached documents.
    If revision > 0, trigger force reindex to rebuild embeddings and cache.
    """
    st.info("⏳ Loading index and resumes (first run may take a few minutes).")
    force = revision > 0
    return run_pipeline(force_reindex=force)


st.title("📄 Resume Screening App powered by LlamaIndex")
st.markdown("---")

# Sidebar: controls
with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔄 Rebuild index (full reindex)"):
        st.session_state["rebuild_counter"] += 1
        st.rerun()

# Load index and documents (cached across reruns)
index, documents = load_index(st.session_state["rebuild_counter"])
engine = index.as_query_engine()

# Two tabs: Search and Browse
tab1, tab2 = st.tabs(["🔍 Search Resumes", "👥 Browse All Candidates"])

with tab1:
    st.subheader("Search across resume embeddings")
    query = st.text_input(
        "Enter search query:",
        placeholder="e.g., 'Python developer with 5 years experience'",
    )
    if query:
        try:
            response = engine.query(query)

            st.info(f"Query: {query}")
            st.markdown("### Answer")
            # Prefer Response.response; fallback to str(response) if not available
            try:
                st.write(response.response)
            except Exception:
                st.write(str(response))

            # Show retrieved source nodes
            try:
                nodes = response.source_nodes or []
            except Exception:
                nodes = []

            if nodes:
                with st.expander(f"📚 Sources ({len(nodes)} retrieved chunks)"):
                    for i, node in enumerate(nodes, 1):
                        score = node.score
                        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
                        md = node.metadata or {}
                        source_name = (
                            md.get("file_name")
                            or md.get("source")
                            or md.get("document_id")
                            or "Unknown"
                        )
                        ctx = node.text or ""
                        st.markdown(f"**Source {i}** — Score: `{score_str}` — File: `{source_name}`")
                        st.markdown("> " + (ctx[:500] + "..." if len(ctx) > 500 else ctx))
                        st.divider()
        except Exception as e:
            st.error(f"Error querying: {str(e)}")

with tab2:
    st.subheader("Browse All Candidate Profiles")

    if not documents:
        st.warning("No resume documents found. Please check the data/resumes directory.")
    else:
        st.info(f"Total resumes loaded: {len(documents)}")

        for idx, doc in enumerate(documents, 1):
            # Access text and metadata directly
            text = doc.text or ""
            md = doc.metadata or {}

            candidate_id = (
                md.get("file_name")
                or md.get("file_path")
                or md.get("source")
                or md.get("document_id")
                or f"Candidate_{idx}"
            )

            with st.expander(f"👤 Candidate #{idx} — {candidate_id}", expanded=False):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 🧑 Candidate Information")
                    try:
                        info = extract_candidate_info(text)
                        st.info(info)
                    except Exception as e:
                        st.warning(f"Could not extract info: {str(e)[:200]}")

                with col2:
                    st.markdown("### ⭐ Professional Summary")
                    try:
                        summary = summarize_experience(text)
                        st.success(summary)
                    except Exception as e:
                        st.warning(f"Could not generate summary: {str(e)[:200]}")

                st.markdown("### 📝 Resume Preview")
                preview = (text[:1000] + "...") if len(text) > 1000 else text
                st.text_area("Resume Content:", value=preview, height=200, disabled=True)

st.markdown("---")
st.caption("Powered by LlamaIndex, OpenAI Embeddings, and ChromaDB")