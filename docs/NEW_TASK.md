# Thêm một task gán nhãn mới

Code không đổi giữa các task. Mọi thứ riêng của task nằm trong `tasks/<tên>.yaml`.

## Dùng được khi
Vật gọi tên được bằng từ thông dụng và có ranh giới rõ: segmentation, detection (suy box từ mask), đếm.
Không dùng cho keypoint, OCR, depth. Phải kiểm tra kỹ với lỗi bề mặt, ảnh y tế, phân biệt SKU.

## Các bước
1. **Định nghĩa nhãn.** `cp tasks/_template.yaml tasks/x.yaml`, viết `definition` cho mỗi class: thế nào là
   một vật, bỏ gì, bị che thì sao. Thiếu mục này pipeline không chạy.
2. **Ảnh chuẩn.** Gán tay mask 10-20 ảnh, lưu COCO ở `<ảnh>/gt.json`. Đặt `"split": "dev"` cho ảnh dùng để
   chỉnh; ảnh còn lại là `test`, chỉ để chấm. Vùng không gán nhãn thì đánh `iscrowd: 1` để không bị tính sai.
3. **Kiểm tra trước khi bật GPU.** `python -m autolabel.pipeline check tasks/x.yaml --images data/x`
4. **Chạy GPU một lần**, đưa vào mọi prompt muốn thử:
   ```bash
   git commit -am "Task x"
   colab/pack.sh tasks/x.yaml data/x x1
   colab new -s x1 --gpu T4
   colab upload -s x1 al_src.tar.gz /content/al_src.tar.gz
   colab upload -s x1 colab/session.sh /content/session.sh
   colab/mount_and_start.sh x1 /tmp/x1     # bấm link cấp quyền trong /tmp/x1/mount_1.log
   colab download -s x1 /content/result.tar.gz runs/x1.tar.gz   # khi log có SESSION_END
   colab stop -s x1
   tar xzf runs/x1.tar.gz -C runs
   ```
5. **Chỉnh trên CPU**, bao nhiêu lần cũng được:
   `pipeline tune ...` gợi ý ngưỡng từ ảnh dev; sửa YAML; `pipeline label ...` xuất và chấm lại.
6. **Đọc `summary.json`**, mục `next_actions`. Chỉ tin số của `test`.

## Chỉnh gì khi gặp lỗi
| Triệu chứng | Sửa | Cần GPU? |
|---|---|---|
| Bỏ sót vật nhỏ hoặc cảnh rất dày | giảm `predict.tile` | Có |
| Bỏ sót một kiểu vật | thêm prompt cho class | Có, chỉ chạy prompt mới |
| Khoanh nhầm thứ khác | thêm vào `exclude.prompts` | Có, chỉ chạy prompt mới |
| Prompt loại trừ bắt đúng nhưng điểm thấp | hạ ngưỡng của nó, đặt `exclude.present_score` để không hại ảnh khác | Không |
| Khoanh thừa điểm thấp | tăng ngưỡng của prompt | Không |
| Mảnh vụn, vệt mảnh | tăng `min_area_rel`, `min_thickness` | Không |
| Một vật hai mask | giảm `dedup_ios` | Không |
| Hai class tranh một vật | thêm vào `exclusive_classes` | Không |

## Output trong `runs/<run>/`
`final/<ảnh>.json` (id, label, center, mask), `final/<ảnh>_view.jpg`, `coco.json`, `review.csv` (ảnh nên duyệt
trước), `summary.json`, `raw/` (kết quả thô, giữ lại để chỉnh trên CPU).
