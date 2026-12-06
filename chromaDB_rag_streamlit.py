import csv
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
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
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

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return len(docs), str(target_db)


if __name__ == "__main__":
    count, db_dir = build_chroma_db()
    print(f"완료: '{COLLECTION_NAME}' 컬렉션에 {count}개 문서 저장 -> {db_dir}")
