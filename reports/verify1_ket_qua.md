# Module verify (Qwen3-VL-4B kiểm tra mask), 2026-12-22

30 ảnh (10 dev, 20 test), khoảng 6.300 mask x 2 kiểu hiển thị, T4, khoảng 0,21 giây/mask/kiểu.

## Qwen so với nhãn mù (124 mask chắc chắn: 77 sản phẩm, 47 không phải)
Người gán nhãn là Claude, xem ảnh trước khi Qwen chạy. Mẫu lấy dư mask điểm thấp nên không đại diện cho tỉ lệ thật.

| | Giữ đúng sản phẩm | Loại đúng thứ không phải | AUC |
|---|---|---|---|
| Kiểu dim | 86% | 79% | 0,861 |
| Kiểu outline | 78% | 75% | 0,862 |
| Chỉ ngưỡng SAM3 hiện tại | 75% | 83% | |

## Cả pipeline (recall / precision / F1)
| Cấu hình | dev | test |
|---|---|---|
| Hiện tại: product 0,6 + box 0,4 | 0,849 / 0,620 / 0,716 | 0,811 / 0,728 / 0,767 |
| Chỉ SAM3: product 0,6 + box 0,6 | 0,845 / 0,672 / 0,749 | 0,804 / 0,765 / 0,784 |
| Chỉ SAM3: product 0,7 + box 0,7 | 0,817 / 0,745 / 0,779 | 0,753 / 0,820 / 0,785 |
| Chỉ SAM3: product 0,6, bỏ box | 0,822 / 0,741 / 0,779 | 0,777 / 0,785 / 0,781 |
| Qwen, không cứu, reject 0,1 | 0,810 / 0,736 / 0,771 | 0,774 / 0,822 / 0,797 |
| Qwen, có cứu (accept 0,5, reject 0,1) | 0,817 / 0,695 / 0,751 | 0,804 / 0,757 / 0,780 |

- Trên test, ở cùng recall khoảng 0,775, Qwen hơn chỉnh ngưỡng khoảng 4 điểm precision. Trên dev thì kém hơn. Kết luận: chưa chứng minh được lợi ích.
- "Cứu" mask điểm thấp không có lợi: recall gần như không vượt mức hiện tại.
- Nhãn `tray`: 7 mask trên 30 ảnh, nhìn phần lớn đúng nhưng quá ít. Nhãn `sign`: 63 mask, xem 18 thì đa số là sản phẩm thật (thẻ trả trước, thùng bị bảng giá che). Không dùng được.
- Bảng test dùng để báo cáo, không để chọn. Câu hỏi cho Qwen có sửa sau khi xem mẫu lấy từ cả ảnh test.
- Đường offline trên Colab cần `USE_HUB_KERNELS=NO`; đã có trong `colab/session.sh`. Job không cần Drive: `DRIVE=0`.
