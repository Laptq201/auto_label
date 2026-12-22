# Holdout 1 (2026-12-22): 20 ảnh SKU-110K mới, cấu hình khoá trước, commit 6e6f544

Chấm theo box GT, IoU 0,5. 976 lượt SAM3, 1,09 s/lượt, VRAM 8,13 GB, cả phiên khoảng 0,64 CU.

| Cấu hình | Mask | Recall | Precision | Lệch đếm |
|---|---|---|---|---|
| Đang dùng | 3.129 | 0,793 | 0,739 | 18,8% |
| Tắt bỏ khay/bảng giá | 3.248 | 0,811 | 0,728 | 18,2% |
| Chỉ prompt "product" | 2.851 | 0,768 | 0,785 | 12,4% |

AP50 0,716. Cổng: recall FAIL, precision FAIL, đếm FAIL, trùng PASS, phân mảnh REVIEW.

- **Luật bỏ khay không tổng quát.** Nó làm mất khoảng 51 sản phẩm có trong GT, chủ yếu ở test_606 (đồ nến, giỏ) và test_655.
- **Vật bị sót (603):** 347 đã có ứng viên trong raw nhưng bị ngưỡng hoặc bộ lọc loại; 256 không có ứng viên khớp, riêng test_681 chiếm 131.
- **Trần của ứng viên thô:** recall 0,912 (ngưỡng 0,1, trước khi lọc). 18/20 ảnh từ 0,94 trở lên; test_606 0,765; test_681 0,288.
- **test_681** (bàn chải treo): "product" và "box" gần như không nhận ra. Chỉ còn 5 mask trên 184 sản phẩm.
- **Precision bị đánh giá thấp.** test_64: hai kệ xà phòng dưới cùng không có trong GT, nên các mask đúng bị tính là thừa. Chưa đo mức độ trên cả bộ.

## So sánh bật/tắt từng module (2026-12-22, `pipeline compare`, CPU)

Mốc là cấu hình mới của `retail_shelf`: `sam3 -> dedup -> shape`, đã tắt `exclude`.

| Thay đổi | Mask | Recall | Precision | Thêm đúng | Mất đúng |
|---|---|---|---|---|---|
| Mốc | 3.248 | 0,811 | 0,728 | | |
| Bật `exclude` (bỏ khay, bảng giá) | 3.129 | 0,793 | 0,739 | 1 | 52 |
| Tắt `dedup` | 10.478 | 0,831 | 0,231 | 59 | 0 |
| Tắt `shape` | 3.510 | 0,811 | 0,674 | 2 | 0 |
| Bỏ prompt "product" | 1.669 | 0,405 | 0,708 | 6 | 1.189 |
| Bỏ prompt "box" | 2.886 | 0,777 | 0,785 | 12 | 110 |

`dedup`, `shape` có lợi rõ. `exclude` lỗ. "box" là đánh đổi: thêm 110 sản phẩm đúng, đổi lại nhiều mask bị tính là thừa hơn.
