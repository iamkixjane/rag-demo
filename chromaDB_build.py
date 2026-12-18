from pathlib import Path
from rag_core import COLLECTION_NAME, DEFAULT_DB, build_chroma_db

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    count, db_dir, rebuilt = build_chroma_db(base_dir=base_dir, db_path=DEFAULT_DB, collection_name=COLLECTION_NAME)
    status = "재구축 완료" if rebuilt else "변경 없음 (기존 DB 유지)"
    print(f"{status}: '{COLLECTION_NAME}' 컬렉션에 {count}개 청크 저장 -> {db_dir}")
