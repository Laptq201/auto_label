# 23 ảnh tiệm sữa của người dùng (2026-12-23)

Một phiên T4, SAM3, 598 lượt, 0,97 s/lượt. Chọn từ 86 ảnh khác nhau, cùng một tiệm. Không có GT; số đếm là Claude đếm bằng mắt trên ảnh kết quả, chưa ai soát.

## Kệ lon, 10 ảnh (`tasks/my_shelf.yaml`)
| | Trung vị, 0,5 (bản đã chạy) | `size_ref: covered`, 0,4 (bản sửa) |
|---|---|---|
| Lon chính tìm được, trên khoảng 546 | 544 | 541 |
| Mask ngoài kệ chính | 190 | 46 |

Trung vị bị hàng nhỏ phía sau kéo xuống ở ke_739, ke_797, ke_800. Mốc mới chọn trên chính 10 ảnh này, nên cần ảnh mới để xác nhận. Phần mất là lon bị che hoặc bị cắt ở mép.

## Toàn cảnh, 5 ảnh
Kệ chính tốt; dãy lon xa bị bỏ đúng ý. Còn lẫn hộp quà phía sau, hàng trong tủ kính, cuộn trong khay. Chưa đếm.

## Tủ mát, tủ đông, 8 ảnh
Ngưỡng 0,6 bỏ sót hầu hết hũ sữa chua: hũ chỉ được 0,3-0,6 điểm. Bộ lọc tiền cảnh cũng làm mất hàng thật. `tasks/my_cooler.yaml` (product 0,3, không lọc tiền cảnh) tăng từ 233 lên 876 mask, nhưng hũ trắng ở cánh trái vẫn sót nhiều và có thêm mask sai (băng dính, tờ quảng cáo, vệt loá). Chưa dùng làm nhãn được.

### Hũ trắng ở cánh trái tủ mát, 306 hũ đánh dấu tay trên 4 ảnh (`experiments/cooler`)
| Ngưỡng `product` | Hũ tìm được |
|---|---|
| 0,6 | 4/306 |
| 0,3 | 96/306 |
| 0,2 (đang dùng) | 223/306 |
| 0,1 | 272/306, nhiều mask lạ hơn |

Theo ảnh ở 0,2: 756 82/84, 753 79/82, 752 42/80, 754 20/60. Hạ ngưỡng không đủ ổn định: hũ trơn không có nhãn nên câu "product" cho điểm thấp. Lượt thử kế tiếp: câu nhắc gọi tên hũ và ảnh gốc 3264 px.

Lượt thử câu nhắc lần 1 (2026-12-23) dừng sau 7 phút: ảnh 3264 px làm T4 hết bộ nhớ khi phóng mask. Đã sửa bằng `masks_in_chunks`. Phần kịp chạy, ảnh 752, 2000 px: "yogurt cup" ngưỡng 0,5 được 80/80 hũ, "product" ngưỡng 0,2 được 42/80. Chưa kiểm chứng trên ảnh khác. Không cần ảnh 3264 px.

### Lượt thử câu nhắc, đủ 4 ảnh (2026-12-23, một T4, 260 lượt SAM3 thêm)
Chọn trên 752 + 756, kiểm chứng trên 753 + 754. Mốc đặt trước: 90% ở phần kiểm chứng.

| Câu nhắc, ngưỡng | Chọn | Kiểm chứng |
|---|---|---|
| product 0,2 | 124/164 | 99/142 |
| **yogurt cup 0,6** | 160/164 | **140/142 (98,6%)** |
| container 0,6 | 157/164 | 140/142 |

`tasks/my_cooler.yaml` nay dùng yogurt cup, container, bottle, box 0,6 và product 0,5. Cả 8 ảnh: 992 mask (product 0,2: 1.144). Phần ngoài 306 hũ chỉ xem bằng mắt: còn nhầm tờ quảng cáo, băng dính, hình in trên vỏ tủ; tủ đông sót chai và gói ở chỗ loá, mờ. Bốn ảnh cùng một tủ, nên chưa rõ ở tủ khác ra sao.
