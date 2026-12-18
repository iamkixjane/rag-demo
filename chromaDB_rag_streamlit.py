import os
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

from rag_core import (
    COLLECTION_NAME,
    DEFAULT_DB,
    EMBED_MODEL_NAME,
    KoSrobertaEmbeddingFunction,
    build_chroma_db,
)

load_dotenv()


def get_openai_api_key() -> str:
    try:
        if "OPENAI_API_KEY" in st.secrets and st.secrets["OPENAI_API_KEY"]:
            return str(st.secrets["OPENAI_API_KEY"])
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY", "")


@st.cache_resource(show_spinner="임베딩 모델 및 ChromaDB를 초기화하는 중...")
def init_rag_resources(db_path: str = DEFAULT_DB, collection_name: str = COLLECTION_NAME):
    base_dir = Path(__file__).resolve().parent
    count, resolved_db, _ = build_chroma_db(
        base_dir=base_dir,
        db_path=db_path,
        collection_name=collection_name,
        force_rebuild=False,
    )
    embedder = KoSrobertaEmbeddingFunction(EMBED_MODEL_NAME)
    client = chromadb.PersistentClient(path=resolved_db)
    collection = client.get_collection(name=collection_name)
    return embedder, collection, resolved_db, count


def generate_answer(query: str, contexts: List[Dict[str, Any]], model_name: str = "gpt-4o-mini") -> str:
    api_key = get_openai_api_key()
    formatted_ctx = "\n\n".join(
        f"[출처 {i}: {c['title']} ({c['source']})]\n{c['text']}"
        for i, c in enumerate(contexts, start=1)
    )

    if not api_key:
        bullets = "\n".join(
            f"- **{c['title']}** (`{c['source']}`, 유사도 `{c['score']}`): {c['text']}"
            for c in contexts
        )
        return (
            "⚠️ `OPENAI_API_KEY`가 설정되지 않아 **근거 검색 요약 모드**로 응답합니다.\n\n"
            f"질문 **'{query}'**에 대한 관련 문서:\n{bullets}"
        )

    client = OpenAI(api_key=api_key)
    system_prompt = (
        "당신은 제공된 문서 근거만 사용해 답하는 RAG 챗봇입니다. "
        "근거에 없는 내용은 추측하지 말고 모른다고 답하세요. "
        "답변 끝에는 사용한 [출처 번호]를 명시하세요."
    )
    user_prompt = f"질문: {query}\n\n참고 문서:\n{formatted_ctx}"

    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or "답변을 생성하지 못했습니다."


def render_app() -> None:
    st.set_page_config(page_title="RAG 규정 챗봇", page_icon="🤖", layout="wide")
    st.title("🤖 문서 기반 RAG 챗봇")
    st.caption("ChromaDB + Ko-SRoBERTa 검색 + LLM 근거 기반 응답")

    embedder, collection, db_dir, _ = init_rag_resources()

    with st.sidebar:
        st.subheader("DB 및 모델 설정")
        st.write(f"**컬렉션:** `{COLLECTION_NAME}`")
        st.write(f"**저장 청크 수:** `{collection.count()}`개")
        st.write(f"**디바이스:** `{embedder.device}`")
        st.write(f"**경로:** `{db_dir}`")
        top_k = st.slider("검색 결과 수 (Top-K)", min_value=1, max_value=5, value=3)
        llm_model = st.selectbox("응답 모델", ["gpt-4o-mini", "gpt-4o"], index=0)
        if st.button("문서 변경 반영 (DB 재빌드)"):
            base_dir = Path(__file__).resolve().parent
            build_chroma_db(base_dir=base_dir, force_rebuild=True)
            init_rag_resources.clear()
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("검색 근거 보기"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['title']}** (`{s['source']}` | 유사도 `{s['score']}`)")
                        st.write(s["text"])

    query = st.chat_input("규정이나 문서 내용에 대해 질문해 보세요.")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    query_vec = embedder.embed_texts([query], batch_size=1)
    results = collection.query(
        query_embeddings=query_vec,
        n_results=min(top_k, max(collection.count(), 1)),
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    contexts: List[Dict[str, Any]] = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        contexts.append(
            {
                "title": (meta or {}).get("title", f"문서 {i}"),
                "source": (meta or {}).get("source", "-"),
                "score": round(1 - float(dist), 4) if dist is not None else "-",
                "text": doc,
            }
        )

    with st.chat_message("assistant"):
        with st.spinner("근거 검색 및 답변 생성 중..."):
            answer = generate_answer(query, contexts, model_name=llm_model)
        st.markdown(answer)
        if contexts:
            with st.expander("검색 근거 보기"):
                for s in contexts:
                    st.markdown(f"**{s['title']}** (`{s['source']}` | 유사도 `{s['score']}`)")
                    st.write(s["text"])

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": contexts})


if __name__ == "__main__":
    render_app()
