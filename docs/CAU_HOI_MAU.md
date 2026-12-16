# Bộ câu hỏi mẫu cho chatbot GraphRAG

Dựng từ dữ liệu thật của kho Focus3155: 3.155 bài (IEEE BigData và KDD, 2015–2026), 12.817 tác giả, 21 chủ đề.
Tên tác giả, cơ quan, chủ đề, năm và số liệu đều lấy từ dữ liệu. Câu đánh dấu ✔ đã được chạy thử qua chatbot.

Số liệu tham chiếu: bài nhiều nhất của một tác giả là Philip S. Yu (38), Hui Xiong (24), Hao Liu (21), Jie Tang (20).
Cơ quan nhiều bài nhất: Tsinghua University (138), Alibaba Group (China) (83), UIUC (78).
Chủ đề đông nhất: Big Data Analytics (717), Deep Learning (599), Data Science (385).
Quốc gia: Mỹ 414, Trung Quốc 220, Đức 117. Số bài theo năm đạt đỉnh năm 2024 với 521 bài.

## Local (một thực thể, truy vấn 1–2 bước)

1. ✔ Philip S. Yu công bố những bài nào? (38 bài)
2. Hui Xiong có bao nhiêu bài trong kho và thuộc những chủ đề nào?
3. Jiawei Han đồng tác giả với những ai?
4. Jie Tang và Jiliang Tang có từng viết chung bài nào không?
5. Hao Liu làm việc ở cơ quan nào?
6. Tsinghua University có bao nhiêu bài trong kho?
7. Bài nào dùng phương pháp YOLO?
8. Bài nào dùng bộ dữ liệu ImageNet?
9. ✔ Graph Neural Networks là gì và được dùng ở những bài nào? (câu mô tả, trả lời từ đoạn văn gốc)
10. Alibaba Group (China) đặt ở quốc gia nào?

## Global (toàn kho, thống kê và xếp hạng)

1. Kho có bao nhiêu bài, tác giả, cơ quan?
2. ✔ Năm 2023, kho bài báo tập trung vào những chủ đề nào? (Deep Learning 79, Representation Learning 52, Recommender Systems 48)
3. Số bài thay đổi thế nào từ 2015 đến 2026?
4. Chủ đề nào đông nhất kho?
5. Chủ đề nào tăng nhanh nhất giữa hai kỳ 2019–2020 và 2023–2024?
6. Quốc gia nào có nhiều bài nhất?
7. 10 tác giả có PageRank cao nhất trong mạng đồng tác giả là ai?
8. Mạng đồng tác giả có tính chất thế giới nhỏ (small world) không?
9. Có bao nhiêu cộng đồng Louvain và cộng đồng lớn nhất gồm những ai?
10. So sánh số bài của IEEE BigData và KDD theo từng năm.

## Multi-hop (đi qua nhiều quan hệ hoặc bài trung gian)

1. Những ai đồng tác giả với Philip S. Yu và cũng viết về Graph Neural Networks?
2. Cơ quan nào ở Trung Quốc viết nhiều nhất về Recommender Systems?
3. ✔ Với bài toán Node Classification, các bài áp dụng phương pháp gì?
4. Với bài toán Recommendation, các bài dùng phương pháp nào và bộ dữ liệu nào?
5. Jie Tang và Jiliang Tang nối với nhau qua những người nào?
6. Hui Xiong và Weinan Zhang có cùng cơ quan, hoặc từng cùng cơ quan không?
7. Cơ quan nào hợp tác với Tsinghua University nhiều nhất, và họ đặt ở nước nào?
8. Bài nào của Philip S. Yu cũng thuộc chủ đề Anomaly Detection, và đồng tác giả của các bài đó là ai?
9. Các tác giả trong cộng đồng của Jiawei Han chủ yếu viết về chủ đề gì?
10. ✔ Với bài toán sequential decision making, các bài áp dụng kỹ thuật gì? (kết quả lấy từ đoạn văn, vì đồ thị chưa có liên kết phương pháp cho các bài này)

## Lưu ý khi demo

- Các câu về "từng cùng cơ quan" hoặc "chủ đề của cộng đồng" có thể cho kết quả mỏng: dữ liệu cơ quan chỉ có theo bài.
- Liên kết phương pháp, bài toán, bộ dữ liệu (MENTIONS_*) là ứng viên do máy trích xuất và chỉ phủ vài trăm bài. Câu hỏi qua các quan hệ này sẽ dựa thêm vào đoạn văn gốc.
- Nên chạy thử từng câu trước khi trình bày và chọn những câu cho kết quả rõ.

## Multi-hop có đáp án chuẩn để chấm chính xác

Đáp án chuẩn (gold) tính độc lập từ dữ liệu thô `data/focus3155/*` bằng `Gold` trong `scripts/eval_chatbot.py`, không gọi mã chatbot.
Mỗi câu có đáp án xác định, so khớp được bằng tập hợp hoặc con số.

| # | Câu hỏi | Số bước | Đáp án chuẩn |
|---|---|---|---|
| 1 | Những ai đồng tác giả với Philip S. Yu và cũng viết về Graph Neural Networks? | tác giả → đồng tác giả → chủ đề | 53 người. Đầu danh sách: Suhang Wang (8 bài), Yao Ma (7), Wei Jin (6), Jiliang Tang (5), Xiaohan Li (4), Xiaorui Liu (4) |
| 2 | Cơ quan nào ở Trung Quốc viết nhiều nhất về Recommender Systems? | chủ đề → bài → cơ quan → quốc gia | Tsinghua University (35 bài), Alibaba Group (China) (27), University of Science and Technology of China (24), Huawei Technologies (China) (22) |
| 3 | Tác giả nào viết cả về Graph Neural Networks và Recommender Systems? | giao hai chủ đề | 231 người. Đầu danh sách: Philip S. Yu (10), Jiliang Tang (5), Tong Zhao (5), Chao Huang (4), Xiaohan Li (4) |
| 4 | Yang Cao và Shanika Karunasekera có chung đồng tác giả nào? | 2 bước đồng tác giả | Egemen Tanin |
| 5 | Hui He và Yaxuan Wang có chung đồng tác giả nào? | 2 bước đồng tác giả | Qingsong Wen |
| 6 | Xiao Xiao và Cyrus Shahabi có chung đồng tác giả nào? | 2 bước đồng tác giả | Flora D. Salim |
| 7 | Wenwu Ou và Liu Yang cách nhau mấy bước đồng tác giả? | đường ngắn nhất | 3 bước |
| 8 | Daoyuan Chen và Kaveh Hassani cách nhau mấy bước đồng tác giả? | đường ngắn nhất | 3 bước |
| 9 | Đồng tác giả của Philip S. Yu làm việc ở những cơ quan nào nhiều nhất? | tác giả → đồng tác giả → cơ quan | 132 đồng tác giả. Đầu danh sách: University of Illinois Chicago (20 bài), Jinan University (6), Salesforce (United States) (5), Walmart (United States) (5) |
| 10 | Những cơ quan nào hay đồng tác giả với Tsinghua University? | cơ quan → bài chung → cơ quan khác | Alibaba Group (China) (16 bài chung), Renmin University of China (14), Tsinghua Shenzhen International Graduate School (11), Hong Kong University of Science and Technology (10) |
| 11 | Cơ quan nào ở Mỹ viết nhiều nhất về Anomaly Detection? | chủ đề → bài → cơ quan → quốc gia | Carnegie Mellon University (6 bài), Massachusetts Institute of Technology (5), University of Illinois Chicago (5) |
| 12 | Cơ quan nào ở Đức viết nhiều nhất về Large Language Models? | chủ đề → bài → cơ quan → quốc gia | Fraunhofer Institute for Intelligent Analysis and Information Systems (7 bài), University of Bonn (5), Ludwig-Maximilians-Universität München (3) |
| 13 | Tác giả nào viết cả về Anomaly Detection và Time Series Analytics? | giao hai chủ đề | Kalyan Veeramachaneni (3), Sarah Alnegheimish (3), Dongyu Liu (2), Hao Miao (2) |

Cách chấm: câu 1, 3, 9, 10 so danh sách đầu bảng và tổng số. Câu 2, 11, 12 so cơ quan đứng đầu. Câu 4–6 so đúng người trung gian. Câu 7, 8 so số bước.
Chạy bộ chấm tự động: `python scripts/eval_chatbot.py --model qwen/qwen3.5-9b`.

## Câu hỏi suy luận qua 2–3 node trung gian (có đáp án chuẩn)

Gold tính từ dữ liệu thô như bảng trên. "Node trung gian" là các nút phải đi qua mà câu hỏi không nêu tên.

| # | Câu hỏi | Đường suy luận | Đáp án chuẩn |
|---|---|---|---|
| 14 | Debo Cheng và Evgeny Kharlamov nối với nhau qua những ai? | tác giả → đồng tác giả → đồng tác giả → tác giả (2 node trung gian) | Debo Cheng – Yang Cao – Peer Kröger – Evgeny Kharlamov (đường duy nhất, 3 bước) |
| 15 | Jiafeng Guo và Lifang He nối với nhau qua những ai? | 2 node trung gian | Jiafeng Guo – Bryan Hooi – Philip S. Yu – Lifang He (đường duy nhất) |
| 16 | Bohan Liu và Zeyu Qin nối với nhau qua những ai? | 2 node trung gian | Bohan Liu – Aidong Zhang – Liuyi Yao – Zeyu Qin (đường duy nhất) |
| 17 | Những tác giả nào đã trích dẫn bài của Philip S. Yu? | tác giả → bài → bài trích dẫn → tác giả (2 node trung gian) | 172 tác giả (20 bài của Philip S. Yu được trích dẫn). Đầu danh sách: Xiaohan Li (16 lượt), Wensheng Gan (12), Kannan Achan (11), Zhiwei Liu (10), Luyi Ma (8) |
| 18 | Các bài trích dẫn công trình của Philip S. Yu thuộc chủ đề nào? | tác giả → bài → bài trích dẫn → chủ đề (2 node trung gian) | Recommender Systems (27), Representation Learning (22), Deep Learning (14), Graph Neural Networks (11) |
| 19 | Đồng tác giả của Philip S. Yu làm việc ở những quốc gia nào? | tác giả → đồng tác giả → cơ quan → quốc gia (3 node) | US (82 lượt cơ quan), CN (50), HK (14), AU (3), JP (3) |
| 20 | Cơ quan nào ở Trung Quốc viết nhiều nhất về Recommender Systems? | chủ đề → bài → cơ quan → quốc gia (3 node) | Tsinghua University (35), Alibaba Group (China) (27), USTC (24) |

Lưu ý khi chấm câu 17–19: bài toán này đi qua quan hệ CITES giữa các bài (chỉ trích dẫn trong nội bộ kho, nên số lượng nhỏ) và quan hệ AFFILIATED_WITH, BASED_IN.
Câu 19 đếm theo lượt cơ quan của từng đồng tác giả, một đồng tác giả có thể có nhiều cơ quan, nên con số này lớn hơn số đồng tác giả (132).
