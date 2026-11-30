# Xây dựng một hệ thống đánh giá RAG bằng dữ liệu Tiếng việt

## 1. Bộ dữ liệu 

**UIT-ViQuAD** (Vietnamese Question Answering Dataset) là bộ dữ liệu chuẩn (benchmark) đầu tiên quy mô lớn được xây dựng thủ công dành cho bài toán Đọc hiểu Tự động (MRC) và Hỏi - Đáp (QA) trên tiếng Việt. Bộ dữ liệu do nhóm nghiên cứu tại Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM (UIT) phát triển, thiết kế tương đồng với chuẩn SQuAD của tiếng Anh.   

Nguồn: 
- [HuggingFaca](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0)
- [arxiv](https://arxiv.org/abs/2203.11400)

Hướng dẫn tải: 
```
pip instal dataset

python prepare_data.py
```
