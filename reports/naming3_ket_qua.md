# Module đọc tên (`naming`) trên 40 ảnh `holdout2` (2026-12-22)

WeMM-4B, prompt `short`, đọc từng mask một (6.692 mask), batch 8, L4 ở asia-southeast1. Chấm bằng 100 nhãn cũ của `naming1` (Claude ghi, chưa ai soát).
Ngưỡng gộp xem trên 20 ảnh đầu, kiểm tra lại trên 20 ảnh sau. Script: `experiments/naming/grouping.py`.

| Cả 40 ảnh | Mask phải đọc | Đúng /78 | Sai | Trống | Loại hàng /97 |
|---|---|---|---|---|---|
| Đọc từng mask | 100% | 57 | 21 | 0 | 80 |
| Gộp 0,90, đọc 2 | 97% | 55 | 20 | 3 | 81 |
| **Gộp 0,85, đọc 2 (mặc định)** | 90% | 52 | 12 | 14 | 83 |
| Gộp 0,75, đọc 2 | 71% | 45 | 11 | 22 | 84 |

- 20 ảnh sau, gộp 0,85: 29 đúng, 7 sai, 7 trống; đọc từng mask: 31 đúng, 12 sai. Cùng chiều với 20 ảnh đầu (23/5/7 so với 26/9/0).
- Gộp gần như không tăng tốc. Tác dụng thật là đối chiếu: hai lần đọc khác nhau thì để trống thay vì ghi sai.
- WeMM-4B nêu thương hiệu cho 68% mask. Batch 8 cho 100/100 thương hiệu giống đọc từng vật, 1,6 -> 0,48 giây/vật; cả bộ 0,42 giây/mask.
- Module không đổi mask; số đo mask giữ nguyên.

## Chi phí (ước tính, chưa đối chiếu hoá đơn)
- L4 + g2-standard-4 khoảng 1,05 USD/giờ theo giá Iowa (GPU 0,784; CPU 0,14; RAM 0,07; ổ đĩa khoảng 0,07, giả định 200 GB SSD). Chưa đọc được giá Singapore, giả định cao hơn 0-25%.
- Đã dùng khoảng 1,15 giờ máy: 1,2-1,5 USD.
- Đọc tên 1.000 ảnh: khoảng 20 giờ, 20-26 USD.
