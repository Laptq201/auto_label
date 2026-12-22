# Pilot 1 (2026-12-22): SAM3 trên 10 ảnh SKU-110K, Colab T4, commit 7961b37

Recall/precision ở IoU box 0,5; ngưỡng score chọn theo F1 trên chính 10 ảnh này (lạc quan). V0, V1, V3 quét 0,1-0,5; V2 quét 0,1-0,9.

| Biến thể | Recall | Precision | AP50 | AP | Ngưỡng |
|---|---|---|---|---|---|
| V0 cách cũ (cả ảnh, "box", union-find) | 0,297 | 0,573 | 0,230 | 0,119 | 0,4 |
| V1 cả ảnh, "product" | 0,589 | 0,577 | 0,457 | 0,237 | 0,1 |
| V2 tiling 768 px, "product" | 0,764 | 0,778 | 0,762 | 0,401 | 0,7 |
| V3 tiling 768 px, "box" | 0,373 | 0,534 | 0,347 | 0,186 | 0,5 |

- T0 PASS, T1 PASS (+27,5 điểm recall ở ngưỡng 0,1), T8 PASS (2.885 mask khớp từng pixel).
- T3 recall FAIL (< 0,85), T4 precision FAIL (< 0,80), T5 đếm REVIEW (lệch 9,5%), T6 trùng PASS (0,4%), phân mảnh/gộp REVIEW (6,1%).
- Trần recall của V2 là 0,863 ở ngưỡng 0,1: hạ ngưỡng không cứu được phần còn sót.
- test_1067 (recall 0,20 ở ngưỡng 0,6): GT chỉ khoanh mặt trước thùng, SAM3 khoanh cả thùng. Đây là lệch quy ước nhãn, một phần không phải lỗi model. Bỏ ảnh này, V2 ở ngưỡng 0,7 đạt recall 0,797 / precision 0,797.
- Một số "false positive" là sản phẩm thật không có trong GT (thẻ quà tặng, hàng ở kệ bên).
- Lỗi thật: mảnh nhỏ (nắp chai, cạnh hộp), giỏ hàng lộn xộn ở test_104.
- Tốc độ 1,33 s/forward, đỉnh VRAM 7,94 GB, phần segment 8,4 phút, tổng khoảng 0,3 CU cho máy al2.

## Output cuối: segment có id ở giữa (quyết định 2026-12-22)

- Mỗi vật là một mask bao cả vật (thùng: mọi mặt nhìn thấy). `id` vẽ tại `center`, điểm nằm sâu nhất trong mask. Không dùng box làm output.
- Vì vậy box GT của SKU-110K (chỉ mặt trước) chỉ còn là số tham khảo; cần GT dạng mask để chấm đúng.
- Prompt "box" yếu trên cả bộ nhưng mạnh với thùng. test_1067, số mask ở mảng thùng bên phải: "product" 0,6 được 1; "box" 0,4-0,5 được khoảng 66-76.
- Gộp "product" >= 0,6 với "box" >= 0,4 (`autolabel/ensemble.py`), theo box GT: recall 0,850, precision 0,581 (chỉ "product" 0,6: 0,824 / 0,694).
- Precision giảm một phần do "box" khoanh khay trưng bày (test_1003) và thùng, hộp không có trong GT; chưa đo tỉ lệ.
- Còn lỗi: mặt trên chồng thùng bị gộp hoặc tách (45, 113, 114, 120 ở test_1067), mảnh hẹp của hàng phía sau.

## Chuyển sang khuôn mẫu (2026-12-22)

- `autolabel/` chạy theo `tasks/retail_shelf.yaml`. Đối chiếu trên kết quả thô của pilot 1 (chưa bật lọc mới): 1.875 mask,
  recall 0,8501, precision 0,5808, trùng khớp bản cũ. Các script cũ (`run_session`, `ensemble`) xem ở commit 6c30a66.
- Lọc mảnh vụn (`min_area_rel` 0,2, `min_thickness` 0,4), 5 ảnh test: precision 0,693 -> 0,760, recall 0,887 -> 0,886.
  5 ảnh dev (có test_1067): 0,473 -> 0,493, recall 0,803 -> 0,801. Chấm theo box GT, IoU 0,5.
- Bỏ khay: xem Pilot 2 bên dưới.

## Pilot 2 (2026-12-22): bỏ khay với SAM3 thật, commit e58f463, cùng 10 ảnh, thêm prompt "display tray", "price tag"

- 520 lượt, 0,95 s/lượt, VRAM 7,93 GB. Cả phiên tốn khoảng 0,3 CU.
- "display tray" nhận đúng khay nhưng điểm thấp (phần lớn 0,1-0,25, cao nhất 0,52). Ngưỡng 0,4 ban đầu chỉ bỏ 4 mask: KHÔNG đạt.
- Hạ xuống 0,1 cho mọi ảnh: bỏ được khay nhưng mất 16 hộp ở test_1. Bảo vệ mask điểm cao: không tách được, vì khoảng nửa số khay cũng trên 0,8.
- Chọn: ngưỡng 0,1, chỉ áp dụng khi ảnh có ít nhất một khay >= 0,4 (`exclude.present_score`).
  test_1003: 220 -> 154 mask, còn sót 8 khay (đếm bằng mắt). test_1: không mất hộp nào.
- Loại nhầm: 2 thùng nước ngọt ở test_1067 (Sprite, Dr Pepper trên cùng), 1 hộp ở test_1070, và vài hộp trên bàn phía sau ở test_1067.
- Luật được chọn trên chính các ảnh này và chỉ một ảnh có khay, nên chưa có bằng chứng nó tổng quát.
- Cả 10 ảnh: 1.746 -> 1.675 mask. 5 ảnh test: recall 0,884, precision 0,758, AP50 0,820. Vẫn chưa qua cổng precision và đếm.
