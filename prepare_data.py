"""Dựng bộ benchmark truy xuất (định dạng BEIR) từ UIT-ViQuAD 2.0.

Chạy: python prepare_data.py  →  data/corpus.jsonl, data/queries.jsonl, data/qrels/test.tsv
"""
import csv
import json
import os
from collections import defaultdict

from datasets import load_dataset

ds = load_dataset("taidng/UIT-ViQuAD2.0")

OUT = "data"
os.makedirs(f"{OUT}/qrels", exist_ok=True)

# 1. Corpus: mỗi context duy nhất (của MỌI split) thành một tài liệu, giữ cả title
ctx_to_id: dict[str, str] = {}
corpus: list[dict] = []
for split in ds.values():
    for row in split:
        ctx = row["context"].strip()
        if ctx not in ctx_to_id:
            doc_id = f"d{len(ctx_to_id)}"
            ctx_to_id[ctx] = doc_id
            corpus.append({"_id": doc_id, "title": row.get("title", ""), "text": ctx})

# 2. Queries + qrels: chỉ lấy câu hỏi của split đánh giá, bỏ câu không có đáp án
query_split = "test" if "test" in ds else "validation"
queries: list[dict] = []
qrels: dict[str, set[str]] = defaultdict(set)
seen: set[str] = set()
dropped = 0
for i, row in enumerate(ds[query_split]):
    if row.get("is_impossible", False) or not row["answers"]["text"]:
        dropped += 1
        continue
    qid = str(row["id"])
    if qid in seen:                      # id trùng trong dữ liệu gốc → đặt id mới
        qid = f"q{i}"
    seen.add(qid)
    queries.append({"_id": qid, "text": row["question"].strip()})
    qrels[qid].add(ctx_to_id[row["context"].strip()])   # KeyError ở đây = context không có trong corpus

# 3. Ghi 3 file định dạng BEIR
with open(f"{OUT}/corpus.jsonl", "w", encoding="utf-8") as f:
    for doc in corpus:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

with open(f"{OUT}/queries.jsonl", "w", encoding="utf-8") as f:
    for q in queries:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

with open(f"{OUT}/qrels/test.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["query-id", "corpus-id", "score"])
    for qid, doc_ids in qrels.items():
        for doc_id in sorted(doc_ids):
            w.writerow([qid, doc_id, 1])

# 4. Tự kiểm tra + thống kê
assert queries, "Không còn câu hỏi nào: split đánh giá có thể không công bố đáp án"
assert len(qrels) == len(queries)

n_docs, n_q = len(corpus), len(queries)
print(f"Split câu hỏi          : {query_split}")
print(f"Số đoạn văn (corpus)   : {n_docs:,}")
print(f"Số câu hỏi hợp lệ      : {n_q:,}")
print(f"Số câu hỏi bị bỏ       : {dropped:,}")
print(f"Độ dài TB đoạn văn     : {sum(len(d['text'].split()) for d in corpus) / n_docs:.1f} tiếng")
print(f"TB đoạn đúng / câu hỏi : {sum(len(v) for v in qrels.values()) / n_q:.2f}")
