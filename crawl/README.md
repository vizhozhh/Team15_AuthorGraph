# Pipeline thu thập và dựng dữ liệu (khôi phục)

Các script trong thư mục này được lấy lại từ commit `451fa5e` (thư mục `scripts/` cũ). Chúng bị gỡ khỏi bản phát hành công khai ở commit `4fb68f4`. Đã kiểm tra cú pháp, **chưa chạy lại**, và chưa kiểm xem chúng còn tương thích với dữ liệu hiện tại.

Các script dùng import phẳng (`from common import ...`), nên chạy từ trong thư mục này:

```bash
cd crawl
python 01_fetch_arxiv.py
```

`common.py` đặt gốc dự án là thư mục cha của `crawl/`, nên dữ liệu thô và kết quả ghi vào `data/`, `results/`, `edges/` ở gốc repo.

## Thứ tự các bước

| Bước | Script | Việc làm |
| --- | --- | --- |
| 1 | `01_fetch_arxiv.py` | Crawl arXiv API, mỗi năm 2015–2026 một truy vấn, trang 2.000 bài, nghỉ 5 giây, lưu đệm |
| 2 | `02_select_5000.py` | Chọn đúng 5.000 bài theo 8 nhóm; đối chiếu nơi công bố bằng `verify_venue.py` |
| 3 | `03_enrich_openalex.py` | Ghép từng bài với OpenAlex (ORCID, ROR, tài liệu tham khảo) |
| 4 | `04b_fetch_html.py` | Tải toàn văn HTML từ ar5iv |
| 5 | `05b_parse_html.py` | Tách tác giả, email, cơ quan, tài liệu tham khảo (cần GROBID) |
| 6 | `06_build_mentions.py` | Bảng mention: mỗi vị trí tác giả của mỗi bài một dòng |
| 7 | `07_resolve_authors.py` | Định danh tác giả (ORCID, rồi tên và email, rồi tên và mã OpenAlex) |
| 8 | `08_resolve_orgs.py` | Gán mã ROR cho cơ quan |
| 9 | `09_extract_keywords.py`, `09b_author_keywords.py` | Từ khóa NLP (spaCy, KeyBERT) và từ khóa tác giả tự khai |
| 10 | `10_link_citations.py` | Nối tài liệu tham khảo với tác giả trong đồ thị |
| 11 | `11_build_edges.py` | Xuất 14 loại cạnh ra CSV |

Các tệp còn lại: `common.py`, `emails.py`, `fulltext.py`, `html_doc.py`, `names.py`, `tei.py` (hàm dùng chung), `eval_identity.py` (đo độ đúng định danh), `export_dataset.py`, `validate_dataset.py`, `run_dataset.sh` (chạy bước 6–8 rồi xuất và kiểm).

## Chưa khôi phục

Bước nạp Neo4j (`12_load_neo4j.py` trở đi) và các script phân tích đồ thị cũ không nằm trong thư mục này. Bản nạp Neo4j hiện dùng `scripts/restore_base5000.py`.

## Thư viện cần thêm

`requirements.txt` hiện tại không có các thư viện mà pipeline này dùng: `lxml`, `rapidfuzz`, `Unidecode`, `pyarrow`, `spacy`, `sentence-transformers`, và có thể `duckdb`. Cần cài thêm trước khi chạy.
