# Báo cáo Bài tập lớn: Xây dựng Mạng xã hội học thuật về Khoa học dữ liệu và Dữ liệu lớn dựa trên Xử lý ngôn ngữ tự nhiên

Đề tài 31 - Học phần Phân tích Mạng xã hội (INT3235E_1)  
Trường Đại học Công nghệ - Đại học Quốc gia Hà Nội (UET - VNU)

---

## 1. Thông tin chung

- **Tên đề tài:** Xây dựng mạng xã hội học thuật về Khoa học dữ liệu và Dữ liệu lớn dựa trên Xử lý ngôn ngữ tự nhiên (Báo cáo Bài tập lớn - Đề tài 31)
- **Học phần:** Phân tích Mạng xã hội (Mã học phần: INT3235E_1)
- **Trường:** Đại học Công nghệ - Đại học Quốc gia Hà Nội
- **Giảng viên hướng dẫn:** TS. Trần Mai Vũ
- **Nhóm thực hiện: Nhóm 15**
  - **Chu Anh Trường (MSV: 23020577):** Thu thập dữ liệu, phân loại nhóm bài báo (Tier), thiết kế 14 loại quan hệ và xây dựng pipeline nạp dữ liệu vào cơ sở dữ liệu đồ thị Neo4j.
  - **Phạm Quang Vinh (MSV: 23020580):** Xử lý toàn văn HTML/LaTeX qua GROBID, chuẩn hóa định danh tác giả và tổ chức (ROR/ORCID/OpenAlex), trích xuất chủ đề và lĩnh vực bằng NLP (spaCy, KeyBERT), đối soát chéo dữ liệu bằng DuckDB/SQL và phân tích các chỉ số cấu trúc mạng.

---

## 2. Tổng quan dữ liệu và mô hình đồ thị

### 2.1. Nguồn dữ liệu
Dữ liệu nghiên cứu gồm 5.000 bài báo khoa học thuộc lĩnh vực Khai phá dữ liệu (Data Mining), Khoa học dữ liệu (Data Science) và Dữ liệu lớn (Big Data) xuất bản trong giai đoạn 2015-2026. Bộ dữ liệu được thu thập từ arXiv, ar5iv (toàn văn định dạng HTML dựng từ mã nguồn LaTeX), kết hợp siêu dữ liệu từ OpenAlex, Crossref và Research Organization Registry (ROR). Toàn bộ 5.000 bài báo được phân loại chặt chẽ theo 8 nhóm (Tier) dựa trên độ uy tín của hội nghị/tạp chí chuyên ngành và sự tương đồng về từ khóa.

### 2.2. Quy mô đồ thị trên Neo4j
- **Tổng số nút:** 20.779 nút
  - `Author`: 18.614 nút (định danh duy nhất qua khóa `authorId`).
  - `Organization`: 2.165 nút (định danh duy nhất qua mã ROR `rorId`).
- **Tổng số cạnh:** 1.863.829 cạnh thuộc 14 loại quan hệ.
- **Thuộc tính kiểm chứng (evidence):** Tất cả các cạnh giữa các tác giả và tổ chức đều lưu trữ danh sách mã định danh bài báo arXiv làm bằng chứng xác thực trong thuộc tính `evidence`.

### 2.3. Bảng thống kê 14 loại quan hệ

| STT | Quan hệ | Chiều | Nhóm quan hệ | Số lượng cạnh | Ý nghĩa ngữ nghĩa |
|---:|---|---|---|---:|---|
| 1 | `CITES` | Có hướng | Trích dẫn | 607.173 | Tác giả A trích dẫn công trình của tác giả B |
| 2 | `FORMER_SAME_ORG` | Vô hướng | Cùng cơ quan | 506.219 | Hai tác giả từng thuộc cùng một tổ chức nhưng không trùng năm công tác |
| 3 | `CO_CITED` | Vô hướng | Trích dẫn | 418.975 | Hai tác giả cùng được đồng trích dẫn trong ít nhất 2 bài báo khác |
| 4 | `COLLEAGUE_OF` | Vô hướng | Cùng cơ quan | 160.284 | Hai tác giả làm việc tại cùng một tổ chức và có năm công tác trùng nhau |
| 5 | `COAUTHOR_WITH` | Vô hướng | Hợp tác | 67.930 | Hai tác giả cùng đứng tên trong ít nhất một công trình nghiên cứu |
| 6 | `MUTUAL_CITES` | Vô hướng | Trích dẫn | 25.565 | Hai tác giả trích dẫn qua lại lẫn nhau trong các công trình |
| 7 | `CROSS_ORG_COAUTHOR` | Vô hướng | Hợp tác | 24.618 | Hai tác giả đồng tác giả nhưng thuộc hai tổ chức khác nhau |
| 8 | `AFFILIATED_WITH` | Có hướng | Tổ chức | 19.756 | Tác giả trực thuộc một tổ chức nghiên cứu (Author -> Organization) |
| 9 | `INTERNATIONAL_COAUTHOR` | Vô hướng | Hợp tác | 11.438 | Đồng tác giả xuyên quốc gia giữa hai tác giả từ hai nước khác nhau |
| 10 | `COLLABORATES_WITH` | Vô hướng | Tổ chức | 8.815 | Hai tổ chức có các nhà khoa học đồng tác giả nghiên cứu chung |
| 11 | `SELF_CITES` | Vòng | Trích dẫn | 7.600 | Tác giả tự trích dẫn công trình nghiên cứu trước đây của chính mình |
| 12 | `FIRST_WITH_LAST` | Có hướng | Hợp tác | 4.467 | Quan hệ hợp tác giữa tác giả đứng đầu và tác giả đứng cuối bài báo |
| 13 | `FREQUENT_COAUTHOR` | Vô hướng | Hợp tác | 718 | Đồng tác giả mật thiết (hợp tác tối thiểu 3 bài trong ít nhất 2 năm) |
| 14 | `PART_OF` | Có hướng | Tổ chức | 271 | Viện/khoa thành viên trực thuộc đại học hoặc viện nghiên cứu mẹ |
| | **Tổng cộng** | | | **1.863.829** | |

### 2.4. Các thuộc tính mở rộng và làm giàu ngữ nghĩa (Enrichment)
Nhằm phục vụ thuật toán phân cụm, phân tích cộng đồng và dự đoán liên kết (GDS), các nút trong đồ thị được làm giàu bằng các trường thông tin trích xuất từ metadata và mô hình NLP (spaCy và KeyBERT):
- **Thuộc tính trên nút `Author`:**
  - `primaryField`: Lĩnh vực nghiên cứu chính của tác giả (ví dụ: *Databases & Data Mining*, *Machine Learning*, *Information Retrieval & Search*).
  - `fields`: Danh sách các lĩnh vực nghiên cứu mà tác giả có bài báo đóng góp.
  - `primaryTopic`: Chủ đề nghiên cứu trọng tâm xuất hiện với tần suất cao nhất.
  - `nlpTopics`: Các chủ đề được trích xuất bằng kỹ thuật NLP từ tiêu đề và tóm tắt bài báo.
  - `allTopics`: Tập hợp hợp nhất giữa từ khóa do tác giả khai báo và chủ đề NLP.
  - `venues`: Danh sách các hội nghị/tạp chí khoa học mà tác giả đã đăng bài.
  - `topTier`: Phân hạng bài báo cao nhất mà tác giả sở hữu.
  - `topics`: Từ khóa chuyên ngành nguyên bản từ bài báo.
  - `nFirstAuthorPapers`: Số lượng bài báo mà tác giả đóng vai trò là tác giả thứ nhất.
  - `nLastAuthorPapers`: Số lượng bài báo mà tác giả đóng vai trò là tác giả cuối cùng (thường là cố vấn/trưởng nhóm nghiên cứu).
- **Thuộc tính trên nút `Organization`:**
  - `primaryField`: Lĩnh vực nghiên cứu thế mạnh chủ đạo của tổ chức.
  - `fields`: Danh sách các lĩnh vực khoa học mà tổ chức có bài báo liên quan.
  - `topTopics`: Các chủ đề nghiên cứu nổi bật nhất của các tác giả thuộc tổ chức.
  - `topVenues`: Các kênh xuất bản (venue) chủ lực của tổ chức.
  - `nPapers`: Tổng số lượng bài báo đóng góp từ các nhà khoa học thuộc tổ chức.

---

## 3. Cấu trúc thư mục dự án

```text
.
├── README.md                      # Tài liệu tổng quan và hướng dẫn nghiệm thu đồ án
├── requirements.txt               # Danh sách thư viện Python cần thiết
├── docker-compose.yml             # Cấu hình container Neo4j (kèm GDS) và GROBID
├── data/
│   └── dataset/                   # Bộ dữ liệu cốt lõi đã xử lý và làm sạch
│       ├── papers_5000.csv        # 5.000 bài báo khoa học chuẩn hóa và phân loại Tier
│       ├── authors.csv            # Danh sách tác giả sau khi chuẩn hóa định danh
│       ├── authorships.csv        # Vai trò, vị trí và thông tin của tác giả trong từng bài
│       ├── references.csv         # Danh sách tài liệu tham khảo
│       └── ref_authors.csv        # Tác giả của các tài liệu tham khảo
├── edges/                         # Các tệp CSV nạp quan hệ và nút vào Neo4j
│   ├── authors.csv                # Dữ liệu thuộc tính nạp nút Author
│   ├── organizations.csv          # Dữ liệu thuộc tính nạp nút Organization
│   ├── CITES.csv                  # Danh sách cạnh trích dẫn
│   ├── COAUTHOR_WITH.csv          # Danh sách cạnh đồng tác giả
│   ├── COLLEAGUE_OF.csv           # Danh sách cạnh đồng nghiệp cùng thời
│   ├── FORMER_SAME_ORG.csv        # Danh sách cạnh đồng nghiệp khác thời
│   ├── CO_CITED.csv               # Danh sách cạnh đồng trích dẫn
│   ├── CROSS_ORG_COAUTHOR.csv     # Danh sách cạnh hợp tác liên tổ chức
│   ├── INTERNATIONAL_COAUTHOR.csv # Danh sách cạnh hợp tác quốc tế
│   ├── MUTUAL_CITES.csv           # Danh sách cạnh trích dẫn lẫn nhau
│   ├── FIRST_WITH_LAST.csv        # Danh sách cạnh tác giả đầu và tác giả cuối
│   ├── FREQUENT_COAUTHOR.csv      # Danh sách cạnh đồng tác giả thường xuyên
│   ├── SELF_CITES.csv             # Danh sách cạnh tự trích dẫn
│   ├── AFFILIATED_WITH.csv        # Danh sách cạnh quan hệ tác giả - tổ chức
│   ├── COLLABORATES_WITH.csv      # Danh sách cạnh hợp tác giữa các tổ chức
│   └── PART_OF.csv                # Danh sách cạnh quan hệ thứ bậc giữa các tổ chức
├── scripts/                       # Mã nguồn xử lý, nạp dữ liệu và phân tích mạng
│   ├── 00_check_services.py       # Kiểm tra kết nối dịch vụ Neo4j và GDS
│   ├── 01_fetch_arxiv.py          # Thu thập dữ liệu thô từ arXiv API
│   ├── 02_select_5000.py          # Lọc và cân đối 5.000 bài báo theo 8 Tier
│   ├── 03_enrich_openalex.py      # Bổ sung siêu dữ liệu tác giả từ OpenAlex API
│   ├── 04b_fetch_html.py          # Tải toàn văn HTML từ ar5iv
│   ├── 05b_parse_html.py          # Bóc tách cấu trúc tác giả, email, viện nghiên cứu
│   ├── 06_build_mentions.py       # Xây dựng danh sách tác giả xuất hiện trong các bài
│   ├── 07_resolve_authors.py      # Thuật toán chuẩn hóa và định danh tác giả (Disambiguation)
│   ├── 08_resolve_orgs.py         # Chuẩn hóa tổ chức học thuật theo cơ sở dữ liệu ROR
│   ├── 09_extract_keywords.py     # Trích xuất từ khóa bằng NLP (spaCy và KeyBERT)
│   ├── 09b_author_keywords.py    # Gán từ khóa đặc trưng cho từng tác giả
│   ├── 10_link_citations.py       # Khớp nối tài liệu tham khảo với danh mục bài báo nội bộ
│   ├── 11_build_edges.py          # Tính toán và xuất 14 loại cạnh ra thư mục edges/
│   ├── 12_load_neo4j.py           # Nạp toàn bộ nút và 14 loại cạnh vào Neo4j
│   ├── 13_graph_stats.py          # Tính toán bậc và xuất số liệu phân bố cơ sở
│   ├── 14_check_gds_ready.py      # Kiểm tra tính sẵn sàng của đồ thị cho thuật toán GDS
│   ├── 15_graph_preview.py        # Xuất ảnh trực quan đồ thị mẫu
│   ├── 16_graph_view.py           # Sinh trang trực quan hóa đồ thị tương tác HTML
│   ├── 17_enrich_neo4j_fields_topics.py # Làm giàu thuộc tính lĩnh vực, chủ đề, venue trên Neo4j
│   ├── 18_verify_neo4j_enrichment.py     # Kiểm chứng độ phủ của các thuộc tính đã làm giàu
│   ├── 19_generate_report_visuals.py    # Tính chỉ số mạng và sinh biểu đồ 300 DPI báo cáo
│   ├── check_edges.py             # Đối soát số lượng và logic của các tệp cạnh
│   ├── common.py                  # Các hàm tiện ích dùng chung
│   ├── emails.py                  # Xử lý chuẩn hóa và gán địa chỉ email tác giả
│   ├── eval_identity.py           # Đo lường độ chính xác thuật toán định danh tác giả
│   ├── export_dataset.py          # Xuất bản dữ liệu sạch ra thư mục data/dataset/
│   ├── run_build.sh               # Kịch bản Bash tự động hóa pipeline dựng đồ thị
│   ├── run_dataset.sh             # Kịch bản Bash tự động hóa pipeline chuẩn bị bộ dữ liệu
│   └── validate_dataset.py        # Kiểm tra tính toàn vẹn và hợp lệ của bộ dữ liệu
├── results/                       # Kết quả tính toán chỉ số mạng và hình ảnh đồ thị
│   ├── figures/                   # 7 biểu đồ phân tích mạng độ phân giải cao (300 DPI)
│   │   ├── fig01_papers_by_tier_and_year.png
│   │   ├── fig02_author_disambiguation_and_email.png
│   │   ├── fig03_14_relationships_distribution.png
│   │   ├── fig04_degree_distribution_loglog.png
│   │   ├── fig05_fields_and_topics_distribution.png
│   │   ├── fig06_top_organizations_and_countries.png
│   │   └── fig07_coauthor_core_network.png
│   ├── degree_*.csv               # Phân bố bậc theo từng loại quan hệ
│   ├── degree_coauthor.png        # Đồ thị phân bố bậc đồng tác giả
│   ├── graph_preview.png          # Ảnh chụp trực quan mẫu đồ thị
│   └── graph_view.html            # Giao diện web tương tác mạng tác giả trọng yếu
└── tests/                         # Các ca kiểm thử tự động (Unit tests)
    ├── test_author_keywords.py
    ├── test_dataset.py
    ├── test_eval.py
    ├── test_html_doc.py
    ├── test_names_emails.py
    ├── test_orgs.py
    ├── test_resolve.py
    └── test_select.py
```

---

## 4. Hướng dẫn cài đặt và tái hiện thực nghiệm

### 4.1. Yêu cầu hệ thống
- Hệ điều hành: Linux, macOS hoặc Windows (có hỗ trợ Docker và Bash/PowerShell).
- Bộ nhớ RAM: Khuyến nghị tối thiểu 8 GB RAM (16 GB nếu chạy các bước bóc tách HTML với GROBID).
- Docker và Docker Compose đã được cài đặt và đang chạy.
- Python: Phiên bản 3.10 đến 3.12.

### 4.2. Các bước triển khai tuần tự

#### Bước 1: Khởi động container Neo4j
Dự án sử dụng Neo4j bản Enterprise/Community tích hợp sẵn thư viện Graph Data Science (GDS). Thư mục `edges/` được gắn (mount) trực tiếp vào đường dẫn `/import` bên trong container.

```bash
docker compose up -d neo4j
```

Kiểm tra trạng thái container bằng lệnh `docker ps` để đảm bảo container `prj-neo4j` đang hoạt động bình thường trên các cổng `7474` (HTTP) và `7687` (Bolt).

#### Bước 2: Thiết lập môi trường ảo Python và cài đặt thư viện
Khởi tạo môi trường ảo Python và cài đặt các gói phụ thuộc từ `requirements.txt`:

```bash
# Trên Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Trên Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Tạo tệp cấu hình `.env` ở thư mục gốc của dự án:
```bash
# Cấu hình kết nối cơ sở dữ liệu Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

#### Bước 3: Nạp dữ liệu cơ sở lên Neo4j
Chạy script `12_load_neo4j.py` để tạo chỉ mục duy nhất (`CONSTRAINT`), xóa dữ liệu cũ (nếu có) và nạp 20.779 nút cùng 1.863.829 cạnh từ thư mục `edges/` qua kỹ thuật giao dịch lô (`LOAD CSV IN TRANSACTIONS`):

```bash
python scripts/12_load_neo4j.py
```

Sau khi hoàn tất, script sẽ in bảng kiểm tra đối chiếu số lượng thực tế giữa các tệp CSV và cơ sở dữ liệu Neo4j.

#### Bước 4: Làm giàu thuộc tính lĩnh vực và chủ đề NLP lên Neo4j
Chạy script `17_enrich_neo4j_fields_topics.py` để tổng hợp siêu dữ liệu từ `data/dataset/` và cập nhật trực tiếp các thuộc tính nâng cao (`primaryField`, `allTopics`, `venues`, `topTier`, `nFirstAuthorPapers`, v.v.) lên các nút `Author` và `Organization`:

```bash
python scripts/17_enrich_neo4j_fields_topics.py
```

Tiếp theo, kiểm chứng kết quả làm giàu dữ liệu và độ phủ các thuộc tính bằng script:
```bash
python scripts/18_verify_neo4j_enrichment.py
```

#### Bước 5: Phân tích mạng xã hội và sinh biểu đồ báo cáo
Chạy script `19_generate_report_visuals.py` để truy vấn trực tiếp đồ thị từ Neo4j, tính toán các chỉ số giải tích mạng (Degree, Density, Clustering Coefficient, Transitivity, LCC) và xuất 7 biểu đồ phân tích chất lượng cao (300 DPI) vào thư mục `results/figures/`:

```bash
python scripts/19_generate_report_visuals.py
```

---

## 5. Tóm tắt kết quả phân tích thực nghiệm nổi bật

### 5.1. Hiệu quả chuẩn hóa định danh tác giả (Author Disambiguation)
Thuật toán phân giải và gộp nút tác giả được đánh giá thực nghiệm dựa trên hai tập nhãn chuẩn độc lập:
- **Tầng Paper ORCID (ORCID chính thức công bố theo bài báo):** Độ chính xác (Precision) đạt **98.5%**, Độ thu hồi (Recall) đạt **99.6%**.
- **Tầng LaTeX ORCID (ORCID tác giả chủ động ghi chú trong mã nguồn TeX):** Độ chính xác (Precision) đạt **99.0%**, Độ thu hồi (Recall) đạt **97.9%**.
- Khi so sánh với phương pháp cơ sở chỉ nhóm theo chuỗi họ tên thông thường (Name-only Baseline), phương pháp cơ sở chỉ đạt độ chính xác 83.6%. Giải pháp kết hợp định danh số (ORCID), tên chuẩn hóa (Unidecode) và cặp tên miền thư điện tử đã loại bỏ triệt để hiện tượng trùng tên tác giả (Homonymy) và phân tách bút danh (Synonymy).

### 5.2. Cấu trúc mạng hợp tác đồng tác giả (`COAUTHOR_WITH`)
- **Số nút tác giả tham gia:** 18.614 tác giả.
- **Số lượng liên kết:** 67.930 cạnh vô hướng.
- **Bậc trung bình (Average Degree):** 7.30 đồng tác giả trên mỗi tác giả.
- **Tác giả trung tâm:** Giáo sư Philip S. Yu sở hữu bậc cao nhất mạng lưới với 171 đồng tác giả, đóng vai trò là cầu nối tri thức học thuật quy mô lớn.
- **Mật độ đồ thị (Graph Density):** $0.000392$ (mạng lưới có cấu trúc thưa đặc trưng của mạng xã hội học thuật thực tế).
- **Hệ số cụm trung bình (Average Clustering Coefficient):** **0.8700**, đi đôi với Độ bắc cầu (Transitivity) đạt **0.7393**. Điều này phản ánh rõ nét tính chất tạo bè phái/nhóm nghiên cứu khép kín (Triadic Closure - hai đồng tác giả của cùng một tác giả có xác suất rất cao sẽ cùng hợp tác với nhau).
- **Thành phần liên thông khổng lồ (Giant Component - LCC):** Bao gồm 7.637 tác giả, chiếm **41.03%** quy mô mạng lưới. Phần còn lại phân rã thành 2.234 thành phần liên thông nhỏ (WCC), minh chứng cho tính chất thế giới nhỏ (Small-World Network) kết hợp với các nhóm nghiên cứu độc lập theo chuyên đề hẹp.

### 5.3. Cấu trúc mạng trích dẫn khoa học (`CITES`)
- **Số lượng liên kết trích dẫn:** 607.173 cạnh có hướng.
- **Bậc trung bình:** 32.62 liên kết trích dẫn trên mỗi tác giả.
- **Tác giả có số lượng trích dẫn cao nhất (Max In-Degree):** Đạt 3.320 lượt trích dẫn nội bộ mạng lưới.
- **Thành phần liên thông lớn nhất (LCC):** Bao quát tới **18.097 tác giả** (chiếm **97.22%** toàn bộ mạng lưới). Khác với mạng đồng tác giả bị phân cụm theo các phòng thí nghiệm, mạng trích dẫn hình thành một đồ thị kết nối khổng lồ gần như toàn diện, phản ánh sự kế thừa và lan truyền tri thức liên tục giữa các trường phái học thuật trong ngành Khoa học dữ liệu và Dữ liệu lớn.

### 5.4. Danh mục biểu đồ phân tích trong báo cáo
Toàn bộ biểu đồ phân tích được lưu trữ tại `results/figures/`:
1. `fig01_papers_by_tier_and_year.png`: Phân bố số lượng 5.000 bài báo khoa học theo 8 nhóm (Tier) và theo năm xuất bản (2015-2026).
2. `fig02_author_disambiguation_and_email.png`: Cơ cấu nguồn định danh tác giả (ORCID, Name-Email, OpenAlex) và tỷ lệ thu thập địa chỉ thư điện tử.
3. `fig03_14_relationships_distribution.png`: Quy mô và tỷ trọng của 14 loại quan hệ trên đồ thị tri thức.
4. `fig04_degree_distribution_loglog.png`: Phân bố bậc trên thang đo Log-Log của mạng đồng tác giả và mạng trích dẫn (chứng minh tính chất không tỷ lệ - Scale-Free Network).
5. `fig05_fields_and_topics_distribution.png`: Phân bố 10 lĩnh vực nghiên cứu và 15 chủ đề khoa học dữ liệu trọng tâm sau khi trích xuất NLP.
6. `fig06_top_organizations_and_countries.png`: Top 15 tổ chức nghiên cứu có số lượng tác giả lớn nhất và phân bố địa lý các quốc gia dẫn đầu.
7. `fig07_coauthor_core_network.png`: Trực quan hóa cấu trúc đồ thị mạng lõi của các tác giả có ảnh hưởng lớn nhất trong cộng đồng Khai phá dữ liệu.

---

## 6. Truy vấn Cypher mẫu trên Neo4j Browser

Người dùng có thể truy cập `http://localhost:7474` để thực hiện các câu truy vấn mẫu sau:

```cypher
// 1. Thống kê số lượng cạnh theo từng loại quan hệ
MATCH ()-[r]->()
RETURN type(r) AS relation, count(r) AS totalEdges
ORDER BY totalEdges DESC;

// 2. Tìm top 10 tác giả có số lượng bài báo nhiều nhất kèm lĩnh vực nghiên cứu chính
MATCH (a:Author)
WHERE a.primaryField IS NOT NULL
RETURN a.name AS authorName, a.primaryField AS mainField, a.nPapers AS paperCount
ORDER BY paperCount DESC LIMIT 10;

// 3. Truy vấn các cặp đồng tác giả mật thiết kèm bằng chứng bài báo
MATCH (a:Author)-[r:FREQUENT_COAUTHOR]-(b:Author)
WHERE a.authorId < b.authorId
RETURN a.name AS authorA, b.name AS authorB, r.weight AS jointPapers, r.evidence AS paperEvidence
ORDER BY jointPapers DESC LIMIT 10;

// 4. Tìm các tổ chức hàng đầu trong lĩnh vực Databases & Data Mining
MATCH (o:Organization)
WHERE o.primaryField = 'Databases & Data Mining'
RETURN o.name AS organization, o.country AS country, o.nPapers AS totalPapers
ORDER BY totalPapers DESC LIMIT 10;
```
