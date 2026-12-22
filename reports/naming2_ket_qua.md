# Vòng 2: WeMM-4B và hai prompt mới (2026-12-22)

Cùng 100 vật, cùng nhãn như `naming1`. Prompt (`prompts.json`) và cách chấm (`score2.py`) commit ở `4611bd4` trước khi chạy. Colab T4, fp16, greedy,
từng vật một. p0 = prompt cũ; p1 = ngắn, có ví dụ; p2 = chép chữ đọc được trước, rồi mới nêu thương hiệu.
Điểm = đúng - sai (kể cả gần đúng) - bịa ở vật không có thương hiệu.

| Cả 100 vật | Điểm | Đúng /78 | Gần đúng | Sai hẳn | Im lặng | Bịa /6 | Nêu ở vật không chắc /16 | Loại hàng /97 | Giây/vật |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B p0 | 34 | 53 | 8 | 11 | 6 | 0 | 2 | 88 | 1,92 |
| Qwen3-VL-4B p1 | 34 | 53 | 8 | 11 | 6 | 0 | 1 | 86 | 1,91 |
| **Qwen3-VL-4B p2** | 37 | 51 | 9 | **5** | 13 | 0 | 2 | 87 | 2,25 |
| WeMM-4B p0 | 32 | 56 | 5 | 17 | 0 | 2 | 12 | 85 | 3,04 |
| WeMM-4B p1 | 35 | 57 | 5 | 16 | 0 | 1 | 7 | 80 | 2,12 |
| WeMM-4B p2 | 34 | 54 | 7 | 13 | 4 | 0 | 3 | 77 | 3,61 |
| WeMM-2B p0 | 31 | 56 | 2 | 20 | 0 | 3 | 13 | 77 | 1,51 |
| WeMM-2B p1 | 28 | 55 | 2 | 21 | 0 | 4 | 13 | 78 | 1,53 |
| WeMM-2B p2 | 37 | 57 | 2 | 18 | 1 | 0 | 8 | 78 | 2,66 |

## Kiểm tra đã định trước
Prompt chọn trên nửa dev: Qwen p2, WeMM-4B p1, WeMM-2B p0. Điểm trên nửa test: 20 / 16 / 4.
Qwen - WeMM-4B: +4, KTC 95% theo ảnh [-5; 15], **chưa phân biệt được**. Qwen - WeMM-2B: +16 [4; 29].
Hai nửa không đều (dev dễ cho WeMM-2B). Đổi vai hai nửa rồi cộng lại: Qwen 37, WeMM-4B 33, WeMM-2B 31.

## Kết luận
- Điểm tổng không tách được ba model trên 100 vật. Khác biệt nằm ở kiểu lỗi: Qwen p2 bỏ trống nhiều hơn và sai hẳn ít hơn.
- Chọn Qwen3-VL-4B với p2 vì nhãn sai hại hơn nhãn trống. Lý do này là ưu tiên của dự án, không phải Qwen đọc giỏi hơn: WeMM đọc đúng nhiều hơn vài vật.
- Prompt p2 giảm bịa ở cả ba model (sai hẳn: 11->5, 17->13, 20->18).

## Giới hạn
100 vật, nhãn do Claude ghi, chưa có người soát, không có tiếng Việt. Cách tính sai hẳn/gần đúng dựa trên độ giống chuỗi.
Qwen p0 trả lời giống hệt vòng 1 nhưng 1,92 giây/vật thay vì 3,13: chưa rõ lý do, nên chỉ so tốc độ trong cùng một vòng.
