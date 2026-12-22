# auto_label

Pipeline tạo annotation data (segment-first) cho ảnh kệ hàng và dữ liệu tổng quát.

## Trạng thái

- Working directory: `~/code/auto_label`
- Compute: Kaggle 2×T4 qua SSH tunnel (`ssh kaggle`), code/data ở `/root/work` trên Kaggle.
- **Lưu ý**: `/tmp/opencode` đã bị xoá khi máy reboot (Dec 2026). Các file còn lại trong repo này được khôi phục từ nội dung đã viết trong phiên làm việc.
- Các file cũ hơn (`run_all.py`, `probe.py`, `vlx_server.py`, `run10.py`, `pf_propose.py`, `sam3_seg.py`, `shape_filter.py`, ...) chỉ còn bản trên Kaggle `/root/work/vlx-test/`; cần tunnel hoạt động để kéo về.

## Cấu trúc

```
pipeline/   segment_text.py
shelf/      shelf_lines.py, shelf_segment.py, shelf_bands.py, combine_segments.py
recog/      recog_bench.py, make_manifest.py, plan.md
```

## Nguyên tắc

- Output cuối là **segment data** (id + label + mask COCO RLE), không phải box.
- Không model nào được là gatekeeper cho discovery: segmentation trước, semantic sau.
- `unknown` không đồng nghĩa `invalid`.
