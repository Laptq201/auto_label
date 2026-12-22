# Đo khách quan: 40 ảnh SKU-110K mới (2026-12-22)

Cấu hình khoá ở commit `6d3c622` trước khi lấy ảnh; không chỉnh gì sau khi thấy kết quả. Ảnh: `data/holdout2`, nguồn 0:3, 0:7, 1:1, 2:8,
seed 1, 6.415 vật, không trùng ảnh cũ. IoU box 0,5. Script: `experiments/holdout2/`.

| Cấu hình | Recall [KTC 95% theo ảnh] | Precision [KTC 95%] | Lệch đếm |
|---|---|---|---|
| Cũ: SAM3, box 0,4 | 0,762 [0,682; 0,835] | 0,684 [0,620; 0,743] | 19% |
| SAM3, box 0,6 | 0,720 [0,622; 0,813] | 0,738 [0,681; 0,788] | 19% |
| **Đang dùng: box 0,6 + pf_rpn** | **0,755** [0,658; 0,843] | **0,723** [0,669; 0,773] | 17% |

- **Không đạt ngưỡng 0,85 / 0,80.** Trung vị mỗi ảnh: recall 0,883, precision 0,745. 25/40 ảnh có recall >= 0,85; 14/40 đạt cả hai.
- pf_rpn: recall +3,4 điểm [1,5; 6,0], precision -1,4 [-3,0; -0,2]. Lợi ích recall lặp lại được trên ảnh mới.
- So với cấu hình cũ: precision +3,7 [1,2; 7,0]; recall -0,5 [-5,3; 3,0], chưa phân biệt được. Mức tăng recall 81 -> 84% lần trước không lặp lại.
- Nâng ngưỡng "box" lên 0,6 là đánh đổi, không phải cải thiện thuần: mất 4 điểm recall, chủ yếu ở test_129.

## 1.575 vật sót
| Lý do | Số vật |
|---|---|
| SAM3 có thấy nhưng điểm dưới ngưỡng | 701 |
| Chỉ PF-RPN thấy, điểm dưới 0,9 | 355 |
| Không có ứng viên nào | 296 |
| Bị dedup loại | 217 |
| Bị lọc hình dạng loại | 6 |

## Ảnh tệ nhất (xem bằng mắt)
- test_129: tường 533 hộp nhỏ, sót 363; riêng ảnh này chiếm 23% số vật sót.
- test_1296: mask lấy cả vỉ, nhãn gốc khoanh từng bàn chải. Lệch quy ước "một đơn vị", không hẳn là sai.
- test_167: ảnh nhoè do rung máy.
- test_911, test_128: có sản phẩm thật được khoanh mà nhãn gốc bỏ trống, nên bị tính là thừa. Chưa đo tỉ lệ trên toàn bộ 40 ảnh.

Phân tích sau khi đã thấy kết quả, chỉ để tìm nguyên nhân: bỏ 3 ảnh đầu thì được 0,836 / 0,737; box 0,4 + pf_rpn được 0,787 / 0,673.
