# Đánh giá hệ thống truy xuất cho RAG tiếng Việt trên UIT-ViQuAD 2.0

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-sentence--transformers-EE4C2C?logo=pytorch&logoColor=white)](https://www.sbert.net/)
[![Dataset](https://img.shields.io/badge/Dataset-UIT--ViQuAD%202.0-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TienNguyen0712/uit-viquad-rag-evaluation/blob/main/notebooks/03_dense.ipynb)

![nDCG@10](https://img.shields.io/badge/nDCG%4010-0.947-2ea44f)
![Recall@1](https://img.shields.io/badge/Recall%401-0.893-2ea44f)
![Recall@10](https://img.shields.io/badge/Recall%4010-0.990-2ea44f)
![Pipeline](https://img.shields.io/badge/pipeline-BM25%20%2B%20bge--m3%20%E2%86%92%20RRF%20%E2%86%92%20rerank-blue)

Dự án xây dựng và đánh giá có kiểm soát tầng **truy xuất (retrieval)** của một hệ thống RAG tiếng Việt: từ BM25 tự cài đặt, dense retrieval, gộp bằng RRF đến rerank bằng cross-encoder. Mọi lựa chọn tham số làm trên tập dev; tập test chỉ chấm một lần, kèm khoảng tin cậy bootstrap và kiểm định ghép cặp.

## Kết quả chính

| Hệ thống | Recall@1 | Recall@10 | MRR@10 | nDCG@10 [CI 95%] |
|---|---|---|---|---|
| BM25 (âm tiết) | 0.701 | 0.919 | 0.777 | 0.812 [0.770, 0.864] |
| Dense (bge-m3) | 0.661 | 0.921 | 0.751 | 0.792 [0.762, 0.831] |
| RRF (BM25 + bge-m3) | 0.759 | 0.962 | 0.836 | 0.868 [0.842, 0.899] |
| **RRF + rerank (bge-reranker-v2-m3)** | **0.893** | **0.990** | **0.932** | **0.947 [0.931, 0.962]** |

*2.102 câu hỏi test thuộc 15 bài viết; khoảng tin cậy 95% bằng bootstrap theo bài viết (2.000 lần).*

![nDCG@10 trên test](figures/ndcg_test.png)

- **BM25 là mốc rất mạnh.** Dense (bge-m3) đứng một mình không vượt được BM25: ΔnDCG@10 = −0.020, CI [−0.059, +0.021].
- **Hai cách tìm kiếm bổ sung cho nhau.** Trong top-10, 116 câu chỉ BM25 tìm đúng và 119 câu chỉ dense tìm đúng. Gộp bằng RRF tăng nDCG@10 thêm +0.056 so với BM25 (p < 0.001).
- **Rerank là bước tăng lớn nhất.** Recall@1 tăng từ 0.759 lên 0.893: sửa đúng top-1 cho 320 câu, làm hỏng 39 câu. Đổi lại, tốc độ chậm hơn hàng trăm lần (cỡ 1–2 giây mỗi câu hỏi trên T4).
- **Lỗi còn lại phần lớn là suýt đúng.** Trong 226 câu sai top-1, đoạn đúng nằm ở hạng 2 với 132 câu. Recall@3 ≈ 0.971.

## Pipeline

```mermaid
flowchart LR
    Q[Câu hỏi] --> B[BM25<br/>tách âm tiết]
    Q --> D[Dense<br/>bge-m3]
    B -->|top-100| R[RRF<br/>k=5, w=0.5]
    D -->|top-100| R
    R -->|top-50| C[Cross-encoder<br/>bge-reranker-v2-m3]
    C --> O[Danh sách xếp hạng]
```

## 1. Dữ liệu

**UIT-ViQuAD 2.0**: bộ dữ liệu đọc hiểu tiếng Việt, gồm các câu hỏi do con người đặt trên đoạn văn Wikipedia, do nhóm nghiên cứu Trường ĐH Công nghệ Thông tin, ĐHQG TP.HCM xây dựng.
Nguồn: [Hugging Face](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) · [arXiv](https://arxiv.org/abs/2203.11400)

Chuyển sang bài toán truy xuất theo định dạng BEIR (`prepare_data.py`):

- Dùng split `validation`; mỗi đoạn văn (context) duy nhất là một tài liệu: **5.317 đoạn**, trung bình khoảng 177 tiếng.
- Giữ **2.653 câu hỏi có đáp án**; bỏ 1.161 câu không có đáp án (`is_impossible`).
- `qrels`: mỗi câu hỏi có đúng 1 đoạn liên quan, là đoạn văn mà người đặt câu hỏi đã đọc.
- **Chia dev/test theo bài viết** (`title`) để câu hỏi của cùng một bài không rơi vào cả hai tập: dev gồm 551 câu / 4 bài, test gồm 2.102 câu / 15 bài.

Dữ liệu không được đưa vào repo. Hãy tải lại bằng `prepare_data.py` và tuân theo điều khoản sử dụng của nhóm tác giả (chỉ dùng cho mục đích nghiên cứu).

## 2. Phương pháp và phát hiện

| Notebook | Nội dung | Phát hiện |
|---|---|---|
| `01_understanding_data` | Khám phá dữ liệu, chia dev/test theo bài viết | Câu hỏi trùng nhiều từ với đoạn đúng, dự báo BM25 sẽ mạnh |
| `02_bm25` | BM25 tự cài đặt (IDF kiểu Lucene, chỉ mục ngược); tách âm tiết so với tách từ (pyvi); grid `k1`, `b` trên dev | Tách âm tiết tốt hơn tách từ: 117 so với 76 câu chỉ một cách tìm đúng, McNemar p ≈ 0.004; fit nhanh hơn khoảng 18 lần (1,3 s so với 22,8 s). Chỉnh tham số gần như không có lợi (+0.0015 nDCG@10). |
| `03_dense` | multilingual-e5-small và bge-m3; embedding đã chuẩn hóa, top-k bằng `argpartition` | bge-m3 ngang BM25 ở Recall@10 nhưng thua ở top-1. Bỏ tiền tố `query:`/`passage:` của e5 chỉ làm nDCG@10 giảm 0.008. |
| `04_hybrid_rerank` | RRF (grid `k`, `w` trên dev); rerank top-N bằng cross-encoder | `k` nhỏ tốt hơn (hạng 1 là tín hiệu mạnh). Reranker nhỏ (mMiniLM) còn làm kém đi khi rerank sâu; reranker phải mạnh hơn tầng truy xuất. |
| `05_analysis` | Bảng cuối, bootstrap theo bài, kiểm định ghép cặp, phân tích lỗi | Xem bên dưới |

### Kiểm định ghép cặp (nDCG@10, bootstrap theo bài; ngưỡng Bonferroni 0.0125)

| So sánh | ΔnDCG@10 | CI 95% | p | Top-1 thắng / thua |
|---|---|---|---|---|
| Dense so với BM25 | −0.020 | [−0.059, +0.021] | 0.33 | 264 / 347 |
| RRF so với BM25 | +0.056 | [+0.034, +0.077] | < 0.001 | 202 / 80 |
| RRF so với Dense | +0.075 | [+0.053, +0.097] | < 0.001 | 310 / 105 |
| Rerank so với RRF | +0.079 | [+0.060, +0.092] | < 0.001 | 320 / 39 |

Khoảng tin cậy theo bài rộng gấp 3–4 lần khoảng tin cậy theo câu. Câu hỏi cùng một bài không độc lập với nhau, nên 2.102 câu thực chất chỉ là 15 nhóm.

### Phân tích lỗi (hệ thống cuối, 226 câu sai top-1)

- 57,5% có đoạn top-1 cùng bài với đoạn đúng. Đoạn đúng nằm ở hạng 2 với 132 câu và ở hạng 2–3 với 166 câu; chỉ 22 câu nằm ngoài top-10.
- Đọc tay 50 câu: … `qrels_thieu` (đoạn top-1 cũng chứa đáp án), … gần đúng, … câu hỏi mơ hồ, … cần suy luận, … khác.

## 3. Chi phí

| Hệ thống | Chi phí mỗi câu hỏi | Cần GPU |
|---|---|---|
| BM25 | khoảng 11 ms (Python thuần) | Không |
| Dense e5-small / bge-m3 | 0,6 ms / 5,1 ms (T4, chưa tính mã hóa corpus: 31 s / 278 s) | Có (khi mã hóa) |
| RRF | không đáng kể | Không |
| Rerank top-50 | … ms (T4, fp16) | Có |

## 4. Hạn chế

- Mỗi câu hỏi chỉ có 1 đoạn đúng trong qrels, nên điểm số bị **đánh giá thấp hơn thực tế** (xem nhãn `qrels_thieu`).
- Dev chỉ có 4 bài viết: thứ hạng giữa BM25 và dense trên dev ngược với trên test, nên việc chọn tham số trên dev còn nhiễu.
- Câu hỏi được viết khi đang nhìn đoạn văn, nên trùng từ nhiều hơn câu hỏi của người dùng thật. Lợi thế của BM25 ở đây có thể không còn trong thực tế.
- Chỉ đánh giá tầng truy xuất, chưa đánh giá câu trả lời do LLM sinh ra.

## 5. Chạy lại

```
pip install -r requirements.txt
python prepare_data.py
```

Sau đó chạy lần lượt `notebooks/01` đến `05`. Mỗi notebook ghi run ra `results/`, và notebook sau chỉ đọc lại. Notebook 03 và phần rerank của 04 cần GPU (Colab T4); các notebook còn lại chạy được trên CPU.

```
├── prepare_data.py
├── notebooks/          # 01_understanding_data → 05_analysis
├── results/            # run *.json, bảng cuối, mẫu lỗi đã gán nhãn (bỏ qua *.npy)
├── figures/
└── data/               # không commit, trừ splits.json
```

## Trích dẫn dữ liệu

```
@inproceedings{nguyen-etal-2020-vietnamese,
    title = "A {V}ietnamese Dataset for Evaluating Machine Reading Comprehension",
    author = "Nguyen, Kiet and Nguyen, Vu and Nguyen, Anh and Nguyen, Ngan",
    booktitle = "Proceedings of the 28th International Conference on Computational Linguistics",
    year = "2020",
    url = "https://aclanthology.org/2020.coling-main.233",
    pages = "2595--2605"
}

@article{Nguyen_2022,
    title = {VLSP 2021-ViMRC Challenge: Vietnamese Machine Reading Comprehension},
    author = {Nguyen, Kiet and Tran, Son Quoc and Nguyen, Luan Thanh and Huynh, Tin Van and Luu, Son Thanh and Nguyen, Ngan Luu-Thuy},
    journal = {VNU Journal of Science: Computer Science and Communication Engineering},
    volume = {38}, number = {2}, year = {2022},
    doi = {10.25073/2588-1086/vnucsce.340}
}
```
