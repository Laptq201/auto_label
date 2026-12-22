# PF-RPN so với WeDetect-Uni (2026-12-22)

30 ảnh (10 dev, 20 test), Colab T4, cùng cách cắt ô 768 px với SAM3. Cách chấm chốt trước khi chạy (`experiments/proposals/score.py`).
SAM3 không có ứng viên nào cho 370/4.197 vật, riêng ảnh bàn chải test_681 chiếm 131.

## Tìm lại vật SAM3 bỏ sót (IoU 0,5, cắt ô)
| | 300 box/ảnh | 900 box/ảnh | Recall toàn bộ @300 | Giây/lượt |
|---|---|---|---|---|
| PF-RPN | 106/370 | 196/370 | 0,842 | 0,67 |
| WeDetect-Base-Uni | 83/370 | 173/370 | 0,814 | 0,27 |
| WeDetect-Large-Uni | 72/370 | 140/370 | 0,802 | chưa ghi |

Chênh ở 300 box, bootstrap theo ảnh, 95%: hơn Base 23 vật [5; 44], hơn Large 34 vật [-3; 85].
Không cắt ô (chỉ ảnh đầy đủ) thì WeDetect hơn PF-RPN: 93 so với 74 ở 300 box. Cắt ô là điều kiện để PF-RPN thắng.

## Ghép vào kết quả SAM3 (recall / precision theo box)
| Cấu hình | dev | test |
|---|---|---|
| Hiện tại (box 0,4) | 0,849 / 0,620 | 0,811 / 0,728 |
| box 0,6 | 0,845 / 0,672 | 0,804 / 0,765 |
| box 0,4 + PF-RPN >= 0,9 | 0,856 / 0,610 | 0,843 / 0,706 |
| **box 0,6 + PF-RPN >= 0,9** | 0,853 / 0,659 | 0,837 / 0,739 |
| box 0,6 + WeDetect-Base >= 0,03 | 0,853 / 0,626 | 0,834 / 0,693 |

- Mức tăng 106 vật (30 ảnh) dồn vào 3 ảnh khó: test_681 +42, test_2379 +26, test_606 +15.
- F1 gần như không đổi khi thêm PF-RPN: đây là đổi precision lấy recall. Lợi cả hai chiều chỉ có khi đi kèm nâng ngưỡng box.
- Ngưỡng 0,9 được chọn sau khi xem cả dev và test, nên số test hơi lạc quan.
- Thang điểm PF-RPN lạ: thấp nhất 0,67, cao nhất 1,26. Ngưỡng phải chỉnh riêng.
- Đầu ra mới chỉ là box. Chưa thử đưa box vào SAM3 để lấy mask.

## Module `pf_rpn` trong pipeline, mask thật (2026-12-22)
PF-RPN ra box theo ô, SAM3 (trọng số thật, gợi ý bằng box) đổi thành mask. 344 lượt PF-RPN 214 s, 11.470 mask 272 s: khoảng 16 s/ảnh.
3.653 mask điểm >= 0,9 trùng box ở mức trung vị 0,94; chỉ 0,1% dưới 0,5.

| Cấu hình (recall / precision / lệch đếm) | dev | test |
|---|---|---|
| Trước: SAM3, box 0,4 | 0,849 / 0,620 / 31% | 0,811 / 0,728 / 18% |
| SAM3, box 0,6 | 0,845 / 0,672 / 21% | 0,804 / 0,765 / 11% |
| **Đang dùng: box 0,6 + pf_rpn 0,9** | 0,853 / 0,659 / 22% | 0,836 / 0,742 / 13% |

- `compare` trên test: bật pf_rpn thêm 93 vật đúng, mất 0.
- Lọc `min_thickness` 0,4 loại nhầm bàn chải, nên mask từ pf_rpn dùng mức riêng 0,2. Thay đổi này thêm khoảng 1 điểm recall trên test,
  được tìm ra khi xem ảnh test_681; trên dev không đổi.
- test_681: recall từ gần 0 lên 0,23, precision 0,38.
- 20 ảnh test đã dùng để ra nhiều quyết định, không còn là ảnh lạ. Cần ảnh mới để có số khách quan.

**Đo lại trên 40 ảnh mới:** 0,755 / 0,723, thấp hơn bảng trên. Xem `holdout2_ket_qua.md`.
