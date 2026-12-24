# Model đang dùng và lý do chọn

Cập nhật 2026-12-24. Trọng số không nằm trong repo. Hầu hết số đo dựa trên nhãn do Claude ghi hoặc đếm, chưa có người soát.

| Việc | Model | Trạng thái | Kết quả |
|---|---|---|---|
| Tìm và khoanh vật | `facebook/sam3` | **Dùng cho mọi task** | [myshelf2](../reports/myshelf2_ket_qua.md), [holdout2](../reports/holdout2_ket_qua.md) |
| Tìm thêm vật SAM3 sót | `tangqh/PF-RPN` (Swin-B), SAM3 đổi box thành mask | Tuỳ task: bật ở `retail_shelf`, tắt ở `my_shelf` và `my_cooler` | [proposals1](../reports/proposals1_ket_qua.md) |
| Kiểm tra mask | `Qwen/Qwen3-VL-4B-Instruct` | Tắt: chưa chứng minh được lợi ích so với chỉnh ngưỡng SAM3 | [verify1](../reports/verify1_ket_qua.md) |
| Đọc tên, thương hiệu | `tencent/WeMM-Ecom-4B` | Tạm dừng, khả năng cao sẽ dùng khi làm tiếp | [naming2](../reports/naming2_ket_qua.md), [naming3](../reports/naming3_ket_qua.md) |

## Đọc tên: WeMM-4B hay Qwen3-VL-4B
Trên 100 vật, điểm tổng chưa phân biệt được hai model. Khác nhau ở kiểu lỗi (78 vật có thương hiệu):

| Model, prompt | Đúng | Sai hẳn | Bỏ trống |
|---|---|---|---|
| WeMM-Ecom-4B, `short` | 57 | 16 | 0 |
| Qwen3-VL-4B, `read_first` | 51 | 5 | 13 |

- Cần đọc được nhiều: WeMM-4B. Cần ít ghi sai: Qwen3-VL-4B.
- Đổi model bằng `naming.model` và `naming.prompt` trong file task. Mỗi model cần đúng prompt của nó.
- WeMM-Ecom-2B sai hẳn nhiều hơn (18-21) nên không chọn.
- Bộ thử không có tiếng Việt: cần thử lại trên ảnh tiệm trước khi dùng thật.

## Đã thử, không dùng
WeDetect-Uni Base/Large (GPL-3.0): tìm lại ít vật SAM3 sót hơn PF-RPN khi cắt ô, 83 và 72 so với 106 trên 370 vật.
Các model khác mới tra cứu, chưa chạy: [vlm_nhe_2026_12](../reports/vlm_nhe_2026_12.md).

## Lấy trọng số
- SAM3: Colab thường chép từ Google Drive (`colab/session.sh`); máy khác đặt `AL_SAM3` trỏ tới thư mục trọng số.
- PF-RPN: `colab/setup_pf_rpn.sh`. Qwen cho bước kiểm tra mask: `colab/fetch_qwen.py`.
- Giấy phép đã ghi nhận: WeMM-Ecom Apache-2.0; PF-RPN Apache-2.0 (trọng số), MIT (code). SAM3 và Qwen3-VL: chưa ghi, xem trang model trước khi dùng thương mại.
