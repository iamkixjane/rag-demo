import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "HYWU-Rule-Documents"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")

SAMPLE_DOCS: List[Dict[str, Any]] = [
    {
        "id": "rule-1",
        "title": "수강신청 및 정정",
        "text": "학생은 매 학기 지정된 수강신청 기간 내에 수강과목을 신청해야 하며, 수강정정 기간 내에 신청 과목을 변경할 수 있습니다.",
        "source": "sample_hywu_rules",
    },
    {
        "id": "rule-2",
        "title": "출석 및 성적 평가",
        "text": "총 수업시간의 4분의 1 이상 결석한 경우 해당 과목의 성적이 출석미달로 처리될 수 있습니다.",
        "source": "sample_hywu_rules",
    },
    {
        "id": "rule-3",
        "title": "휴학 및 복학 절차",
        "text": "일반휴학 또는 군휴학을 원하는 학생은 소정의 절차를 거쳐 휴학원을 제출해야 하며, 휴학 기간 만료 후 복학 신청을 해야 합니다.",
        "source": "sample_hywu_rules",
    },
]


class KoSrobertaEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        self.model_name = model_name
        self.max_length = max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def name() -> str:
        return "ko-sroberta-multitask"

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def embed_texts(self, texts: List[str], batch_size: int = EMBED_BATCH) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                output = self.model(**encoded)
                pooled = self._mean_pooling(output, encoded["attention_mask"])
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embeddings.extend(normalized.cpu().tolist())
        return embeddings

    def __call__(self, input: Documents) -> Embeddings:
        return self.embed_texts(list(input))


def _extract_text(item: Dict[str, Any]) -> str:
    for key in TEXT_KEYS:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    parts = [f"{k}: {v}" for k, v in item.items() if isinstance(v, (str, int, float)) and str(v).strip()]
    return " | ".join(parts)


def load_documents(base_dir: Path) -> List[Dict[str, Any]]:
    candidates: List[Path] = []
    for ext in ("*.json", "*.jsonl", "*.txt", "*.md", "*.csv"):
        for p in base_dir.rglob(ext):
            if any(part in {".venv", ".git", ".idea", "__pycache__", "mychroma"} for part in p.parts):
                continue
            candidates.append(p)

    docs: List[Dict[str, Any]] = []
    for path in sorted(candidates):
        if path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            items = data if isinstance(data, list) else data.get("documents") or data.get("items") or []
            if isinstance(items, list):
                for idx, item in enumerate(items):
                    if isinstance(item, dict):
                        txt = _extract_text(item)
                        if txt:
                            meta = {
                                "source": path.name,
                                "title": str(
                                    item.get("title")
                                    or item.get("조문번호")
                                    or item.get("제목")
                                    or f"{path.stem}-{idx}"
                                ),
                            }
                            docs.append(
                                {
                                    "id": str(item.get("id") or f"{path.stem}-{idx}"),
                                    "text": txt,
                                    "metadata": meta,
                                }
                            )
        elif path.suffix == ".jsonl":
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if isinstance(item, dict):
                    txt = _extract_text(item)
                    if txt:
                        docs.append(
                            {
                                "id": str(item.get("id") or f"{path.stem}-{idx}"),
                                "text": txt,
                                "metadata": {
                                    "source": path.name,
                                    "title": str(
                                        item.get("title")
                                        or item.get("조문번호")
                                        or item.get("제목")
                                        or f"{path.stem}-{idx}"
                                    ),
                                },
                            }
                        )
        elif path.suffix in {".txt", ".md"}:
            raw = path.read_text(encoding="utf-8").strip()
            chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
            for idx, chunk in enumerate(chunks):
                docs.append(
                    {
                        "id": f"{path.stem}-{idx}",
                        "text": chunk,
                        "metadata": {"source": path.name, "title": f"{path.stem} #{idx + 1}"},
                    }
                )
        elif path.suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    txt = _extract_text(row)
                    if txt:
                        docs.append(
                            {
                                "id": str(row.get("id") or f"{path.stem}-{idx}"),
                                "text": txt,
                                "metadata": {
                                    "source": path.name,
                                    "title": str(row.get("title") or row.get("제목") or f"{path.stem}-{idx}"),
                                },
                            }
                        )

    if docs:
        return docs

    return [
        {
            "id": item["id"],
            "text": item["text"],
            "metadata": {"source": item["source"], "title": item["title"]},
        }
        for item in SAMPLE_DOCS
    ]


@st.cache_resource(show_spinner="임베딩 모델 및 ChromaDB를 초기화하는 중...")
def init_rag_resources(db_path: str = DEFAULT_DB, collection_name: str = COLLECTION_NAME):
    base_dir = Path(__file__).resolve().parent
    target_db = Path(db_path)
    if not target_db.is_absolute():
        target_db = base_dir / target_db
    target_db.mkdir(parents=True, exist_ok=True)

    embedder = KoSrobertaEmbeddingFunction(EMBED_MODEL_NAME, MAX_LENGTH)
    client = chromadb.PersistentClient(path=str(target_db))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    docs = load_documents(base_dir)
    if collection.count() == 0 and docs:
        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metadatas = [d["metadata"] for d in docs]
        embeddings = embedder.embed_texts(texts, batch_size=EMBED_BATCH)
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    return embedder, collection, str(target_db)


def build_chroma_db(db_path: str = DEFAULT_DB, collection_name: str = COLLECTION_NAME) -> Tuple[int, str]:
    base_dir = Path(__file__).resolve().parent
    target_db = Path(db_path)
    if not target_db.is_absolute():
        target_db = base_dir / target_db
    target_db.mkdir(parents=True, exist_ok=True)

    docs = load_documents(base_dir)
    embedder = KoSrobertaEmbeddingFunction(EMBED_MODEL_NAME, MAX_LENGTH)
    client = chromadb.PersistentClient(path=str(target_db))
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    metadatas = [d["metadata"] for d in docs]
    embeddings = embedder.embed_texts(texts, batch_size=EMBED_BATCH)
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(docs), str(target_db)


def render_app() -> None:
    st.set_page_config(page_title="HYWU 규정 RAG 검색", page_icon="📚", layout="wide")
    st.title("📚 HYWU 규정 RAG 검색 서비스")
    st.caption("ChromaDB + Ko-SRoBERTa 기반 문서 검색 데모")

    embedder, collection, db_dir = init_rag_resources()

    with st.sidebar:
        st.subheader("DB 상태")
        st.write(f"**컬렉션:** `{COLLECTION_NAME}`")
        st.write(f"**저장 문서 수:** `{collection.count()}`개")
        st.write(f"**경로:** `{db_dir}`")
        top_k = st.slider("검색 결과 수 (Top-K)", min_value=1, max_value=5, value=3)

    query = st.text_input("궁금한 규정이나 키워드를 입력하세요", placeholder="예: 수강신청 정정, 출석 미달, 휴학 절차")
    search_clicked = st.button("검색 실행", type="primary")

    if query or search_clicked:
        q = query.strip()
        if not q:
            st.warning("검색어를 입력해 주세요.")
            return

        query_vec = embedder.embed_texts([q], batch_size=1)
        results = collection.query(
            query_embeddings=query_vec,
            n_results=min(top_k, max(collection.count(), 1)),
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not docs:
            st.info("일치하는 문서를 찾지 못했습니다.")
            return

        st.subheader("검색 결과")
        for idx, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
            title = (meta or {}).get("title", f"문서 {idx}")
            source = (meta or {}).get("source", "-")
            score = round(1 - float(dist), 4) if dist is not None else "-"
            with st.container(border=True):
                st.markdown(f"**{idx}. {title}** (`출처: {source}` | `유사도: {score}`)")
                st.write(doc)


if __name__ == "__main__":
    render_app()
