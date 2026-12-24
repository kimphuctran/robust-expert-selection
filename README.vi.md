# Lựa chọn chuyên gia bền vững — Bất định về cấu trúc phụ thuộc và đánh giá trên mô hình hữu hạn

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

**[Kim Duc Tran](mailto:ductk@donga.edu.vn)** · **[Kim Phuc Tran](mailto:kim-phuc.tran@ensait.fr)** (tác giả liên hệ)

Univ. Lille, ENSAIT, ULR 2461 – GEMTEX – Génie et Matériaux Textiles, Lille, France; International Chair in Data Science and Explainable Artificial Intelligence, IAD, Dong A University, Da Nang, Vietnam.

Mã nguồn cho phép kiểm tra lý thuyết, so sánh các mô hình hữu hạn và môi trường đã hiệu chuẩn, sau đó chạy lại các đánh giá thực nghiệm.

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Hình nghiên cứu từ các kết quả số đã lưu. Kết luận chỉ áp dụng cho các mô hình hữu hạn và quy trình đánh giá được chỉ định.

[Đánh giá mở rộng](figures/evaluation_extensions.png) · [Độ nhạy của mô hình](figures/model_sensitivity.png) · [Mô hình hữu hạn](results/) · [Kho dữ liệu đánh giá](benchmark_archive/)

## Tái lập kết quả

Chạy tại thư mục gốc của kho bằng Python 3.12 và các phiên bản gói đã chỉ định.

```bash
python -m pip install -r requirements.txt
python theory_checks.py
python replay_public_diagnostics.py --archive-root benchmark_archive
```

Quá trình đánh giá lại dùng dự đoán và chiến lược đã cố định, không tải dữ liệu thô hay huấn luyện lại bộ phân loại. [resource.json](resource.json) ghi lệnh tái lập, nguồn dữ liệu và các gói phụ thuộc. [manifest.json](manifest.json) ghi kích thước và mã kiểm tra SHA-256 của mỗi tệp lưu trữ.

Phiên bản tính toán tham chiếu [6ca637a69739](https://github.com/kimphuctran/robust-expert-selection/tree/6ca637a697397e8acc1bdf2fd6cf5b475ff8c41a).

## Đóng góp

**Kim Duc Tran** đóng góp phương pháp, phân tích hình thức, phần mềm, nghiên cứu, kiểm chứng, viết bản đầu và chỉnh sửa. **Kim Phuc Tran** đề xuất ý tưởng, đóng góp phương pháp và hướng dẫn nghiên cứu.
