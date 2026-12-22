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

## Chạy bằng Colab Enterprise (chỉ dùng lệnh, không cần Drive)
Đăng nhập một lần bằng `gcloud auth login`, đặt project/bucket trong `~/.config/auto_label/gcp.env`, rồi:
```bash
colab/enterprise.sh setup                                  # một lần
colab/enterprise.sh run <tên> <src.tar.gz> <script> 2h     # tự tìm T4, hết thì L4; script ghi kết quả vào $OUT
colab/enterprise.sh status                                 # dòng MACHINE = máy đang tính tiền
colab/enterprise.sh get <tên> runs/<tên>
```
Đo 2026-12-22: T4 hết ở mọi khu vực đã thử, L4 có ở asia-southeast1; việc xong thì máy tự xoá. Mỗi project chỉ có quota 1 GPU.
Pipeline đầy đủ chưa chạy ở đây: cần chép trọng số SAM3 vào bucket và sửa `session.sh` để đọc từ đó.

## Module
Mỗi task bật tắt module trong mục `modules`. Module tắt thì không chạy và không tốn GPU.

| Khâu | Module | Việc |
|---|---|---|
| find | `sam3` | tìm vật bằng prompt |
| find | `pf_rpn` | tìm vật không cần prompt bằng PF-RPN, SAM3 đổi box thành mask; chỉ lấp chỗ prompt bỏ sót. Đặt `pf_rpn.label` là class nhận mask (GPU, khoảng 16 giây/ảnh trên T4) |
| filter | `exclude` | bỏ vùng trùng với thứ tìm được bằng `exclude.prompts` |
| filter | `dedup` | mỗi vật một mask, tính riêng từng class |
| filter | `shape` | bỏ mảnh nhỏ, vệt mảnh |
| filter | `exclusive` | các class trong `exclusive_classes` không được đè lên nhau |
| understand | `verify` | Qwen3-VL chọn nhãn cho từng mask, theo `verify.labels` (GPU, khoảng 0,21 giây/mask trên T4) |

**Chọn module bằng số liệu:** `pipeline compare tasks/x.yaml --images data/x --out runs/x` lật từng module và từng
prompt trên ảnh `test`, chạy trên CPU. `d_found` / `d_lost` là số vật đúng được thêm / mất đi so với cấu hình hiện tại.
Module mới mặc định tắt, chỉ bật khi bảng này cho thấy có lợi trên ảnh không dùng để chỉnh.

**Viết module mới:** kế thừa `Module` trong `autolabel/modules.py`, đặt `name`, `stage`, gắn `@register`, viết
`apply(ctx, segs)`. Bộ lọc không xoá segment mà gọi `drop(seg, lý_do)`; danh sách bị loại nằm trong `dropped` của JSON.
Bước nặng (GPU) đặt trong `predict()` và lưu kết quả ra đĩa. Cần xem mask sau bộ lọc thì gọi `run_until()` như `verify`.

## Chỉnh gì khi gặp lỗi
| Triệu chứng | Sửa | Cần GPU? |
|---|---|---|
| Bỏ sót vật nhỏ hoặc cảnh rất dày | giảm `predict.tile` | Có |
| Bỏ sót một kiểu vật | thêm prompt cho class | Có, chỉ chạy prompt mới |
| Khoanh nhầm thứ khác | bật module `exclude`, thêm vào `exclude.prompts` | Có, chỉ chạy prompt mới |
| Prompt loại trừ bắt đúng nhưng điểm thấp | hạ ngưỡng của nó, đặt `exclude.present_score` để không hại ảnh khác | Không |
| Khoanh thừa điểm thấp | tăng ngưỡng của prompt | Không |
| Mảnh vụn, vệt mảnh | tăng `min_area_rel`, `min_thickness` | Không |
| Một vật hai mask | giảm `dedup_ios` | Không |
| Hai class tranh một vật | bật module `exclusive`, thêm vào `exclusive_classes` | Không |

## Output trong `runs/<run>/`
`final/<ảnh>.json` (id, label, center, mask), `final/<ảnh>_view.jpg`, `coco.json`, `review.csv` (ảnh nên duyệt
trước), `summary.json`, `raw/` (kết quả thô, giữ lại để chỉnh trên CPU).
