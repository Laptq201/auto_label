# WeMM-Ecom-2B so với Qwen: đọc tên hàng (2026-12-22)

100 vật cắt từ 37 ảnh của `data/holdout2` (chỉ lấy mask trùng sản phẩm thật; bỏ ảnh nhoè 167 và tường hộp 129). Nhãn do Claude ghi từ ảnh cắt,
commit `48e3d6a` trước khi chạy model; chưa có người soát lại. 78 vật đọc được thương hiệu, 6 vật chắc chắn không có thương hiệu đọc được, 16 vật
người ghi không chắc nên không chấm. Cùng prompt, greedy, không thinking, fp16, T4, từng vật một. Script và câu trả lời: `experiments/naming/`.

| | WeMM-Ecom-2B | Qwen3.5-2B (bản gốc của WeMM) | Qwen3-VL-4B |
|---|---|---|---|
| Thương hiệu đúng | **56/78** | 53/78 | 53/78 |
| Sai gần đúng (lệch vài chữ) | 2 | 5 | 8 |
| Sai hẳn | 20 | 20 | **11** |
| Im lặng khi không đọc được | 0 | 0 | 6 |
| Vẫn nêu thương hiệu ở 6 vật không có | 3 | 6 | **0** |
| Vẫn nêu thương hiệu ở 16 vật không chắc | 13 | 15 | **2** |
| Tên/biến thể | 32/41 | 30/41 | 32/41 |
| Loại hàng | 77/97 | 75/97 | **88/97** |
| Giây mỗi vật / VRAM | 1,56 / 4,5 GB | 2,01 / 4,2 GB | 3,13 / 8,5 GB |

- Thương hiệu WeMM - Qwen3-VL-4B: +3, KTC 95% theo ảnh [-5; 11]: chưa phân biệt được. WeMM - Qwen3.5-2B: +3 [-2; 9]: chưa phân biệt được.
- Loại hàng Qwen3-VL-4B - WeMM: +11 [1; 21].
- WeMM có 3 lần chép lại câu lệnh thay vì trả lời (vật 3, 77, 78; vật 78 nằm trong 3 lần "nêu thương hiệu" ở trên).
- Thêm sau khi thấy kết quả: khi WeMM và Qwen3-VL-4B cùng nêu một thương hiệu (45/84 vật), 43 đúng. Ít nhất một model đúng: 62/78.

## Giới hạn
- 100 vật, tiếng Anh, Trung, Đức; không có tiếng Việt. Vật đã được chọn là mask đúng.
- Bản thử đầu dùng bf16 và bị dừng; ở đó WeMM trả lời "Colgate" cho vật 0, còn fp16 trả lời "Crest" (đúng). Vật mờ có thể đổi đáp án theo kiểu số.
- T4 cần fp16: bf16 làm WeMM chậm khoảng 5-10 lần.
- Khoảng 167 mask/ảnh: đọc hết bằng Qwen3-VL-4B mất gần 9 phút/ảnh, WeMM hơn 4 phút (từng vật một, chưa gộp).
