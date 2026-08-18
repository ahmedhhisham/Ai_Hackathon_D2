import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"

# القرار: اخترنا chunk_size=200 / overlap=0 (Small) بعد تجربة الـ ablation في Day2 notebook
# لأنه سجّل أعلى avg top-3 relevance score (0.706) مقارنة بـ Balanced (0.676) و Large (0.665).
# رغم إنه بيدي عدد chunks أكبر (47)، الدقة كانت الأهم هنا مش عدد الـ chunks.
CHUNK_SIZE = 200
CHUNK_OVERLAP = 0
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
