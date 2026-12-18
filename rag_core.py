import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_DB = "./mychroma"
COLLECTION_NAME = "HYWU-Rule-Documents"
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
MAX_LENGTH = 512
EMBED_BATCH = 32
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
TEXT_KEYS = ("text", "content", "body", "page_content", "chunk", "조문내용", "내용", "본문")
EXCLUDED_DIRS = {".venv", "venv", ".git", ".idea", "__pycache__", "mychroma", ".devcontainer"}
EXCLUDED_FILES = {"requirements.txt", "pyproject.toml", "setup.py", "readme.md"}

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


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class KoSrobertaEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, model_name: str = EMBED_MODEL_NAME, max_length: int = MAX_LENGTH):
        self.model_name = model_name
        self.max_length = max_length
        self.device = get_device()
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


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    chunks: List[str] = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is not None:
            clean[k] = str(v)
    return clean


def _is_excluded_path(path: Path) -> bool:
    if any(part in EXCLUDED_DIRS or part.startswith(".") for part in path.parts):
        return True
    if path.name.lower() in EXCLUDED_FILES:
        return True
    return False


def load_documents(base_dir: Path) -> List[Dict[str, Any]]:
    candidates: List[Path] = []
    for ext in ("*.json", "*.jsonl", "*.txt", "*.md", "*.csv"):
        for p in base_dir.rglob(ext):
            if _is_excluded_path(p):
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
                            title = str(
                                item.get("title")
                                or item.get("조문번호")
                                or item.get("제목")
                                or f"{path.stem}-{idx}"
                            )
                            raw_id = str(item.get("id") or f"{path.stem}-{idx}")
                            for c_idx, chunk in enumerate(_chunk_text(txt)):
                                docs.append(
                                    {
                                        "id": f"{path.stem}::{raw_id}::{c_idx}",
                                        "text": chunk,
                                        "metadata": _sanitize_metadata(
                                            {"source": path.name, "title": title, "chunk_index": c_idx}
                                        ),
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
                        title = str(
                            item.get("title")
                            or item.get("조문번호")
                            or item.get("제목")
                            or f"{path.stem}-{idx}"
                        )
                        raw_id = str(item.get("id") or f"{path.stem}-{idx}")
                        for c_idx, chunk in enumerate(_chunk_text(txt)):
                            docs.append(
                                {
                                    "id": f"{path.stem}::{raw_id}::{c_idx}",
                                    "text": chunk,
                                    "metadata": _sanitize_metadata(
                                        {"source": path.name, "title": title, "chunk_index": c_idx}
                                    ),
                                }
                            )
        elif path.suffix in {".txt", ".md"}:
            raw = path.read_text(encoding="utf-8").strip()
            paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
            doc_idx = 0
            for para in paragraphs:
                for chunk in _chunk_text(para):
                    docs.append(
                        {
                            "id": f"{path.stem}::{doc_idx}",
                            "text": chunk,
                            "metadata": _sanitize_metadata(
                                {"source": path.name, "title": f"{path.stem} #{doc_idx + 1}", "chunk_index": doc_idx}
                            ),
                        }
                    )
                    doc_idx += 1
        elif path.suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    txt = _extract_text(row)
                    if txt:
                        title = str(row.get("title") or row.get("제목") or f"{path.stem}-{idx}")
                        raw_id = str(row.get("id") or f"{path.stem}-{idx}")
                        for c_idx, chunk in enumerate(_chunk_text(txt)):
                            docs.append(
                                {
                                    "id": f"{path.stem}::{raw_id}::{c_idx}",
                                    "text": chunk,
                                    "metadata": _sanitize_metadata(
                                        {"source": path.name, "title": title, "chunk_index": c_idx}
                                    ),
                                }
                            )

    if docs:
        return docs

    return [
        {
            "id": f"sample::{item['id']}",
            "text": item["text"],
            "metadata": _sanitize_metadata({"source": item["source"], "title": item["title"], "chunk_index": 0}),
        }
        for item in SAMPLE_DOCS
    ]


def compute_docs_hash(docs: List[Dict[str, Any]]) -> str:
    payload = json.dumps(
        [{"id": d["id"], "text": d["text"], "metadata": d["metadata"]} for d in docs],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_chroma_db(
        base_dir: Path,
        db_path: str = DEFAULT_DB,
        collection_name: str = COLLECTION_NAME,
        force_rebuild: bool = False,
) -> Tuple[int, str, bool]:
    target_db = Path(db_path)
    if not target_db.is_absolute():
        target_db = base_dir / target_db
    target_db.mkdir(parents=True, exist_ok=True)

    docs = load_documents(base_dir)
    docs_hash = compute_docs_hash(docs)
    hash_file = target_db / f"{collection_name}.hash"

    client = chromadb.PersistentClient(path=str(target_db))
    existing_hash = hash_file.read_text(encoding="utf-8").strip() if hash_file.exists() else ""

    if not force_rebuild and existing_hash == docs_hash:
        try:
            col = client.get_collection(name=collection_name)
            if col.count() == len(docs):
                return col.count(), str(target_db), False
        except Exception:
            pass

    embedder = KoSrobertaEmbeddingFunction(EMBED_MODEL_NAME, MAX_LENGTH)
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
    hash_file.write_text(docs_hash, encoding="utf-8")
    return len(docs), str(target_db), True
