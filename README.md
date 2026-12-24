# auto_label

Pipeline tạo annotation data (segment-first) cho ảnh kệ hàng và dữ liệu tổng quát.

## Dùng nhanh

Một task = một file `tasks/*.yaml`. Hướng dẫn: [docs/NEW_TASK.md](docs/NEW_TASK.md).
Model đang dùng và lý do chọn: [docs/MODELS.md](docs/MODELS.md).

```
autolabel/  khung chung: task (cấu hình), modules (các bước bật/tắt), seg + predict (SAM3, GPU),
            post (ghép module, CPU), compare (so bật/tắt),
            score (chấm điểm), render, export_coco, pipeline (CLI)
tasks/      _template.yaml, retail_shelf.yaml (SKU-110K), my_shelf.yaml (kệ tiệm sữa), my_cooler.yaml (tủ mát, tủ đông)
colab/      pack.sh, mount_and_start.sh, start_job.py, session.sh, wait_and_fetch.sh; enterprise.sh (Colab Enterprise)
```

Kết quả đã đo: [holdout2](reports/holdout2_ket_qua.md) (40 ảnh SKU-110K), [myshelf2](reports/myshelf2_ket_qua.md) (23 ảnh tiệm sữa),
[naming3](reports/naming3_ket_qua.md) (đọc tên). Ảnh, kết quả chạy và trọng số không nằm trong repo.
`pipeline/`, `shelf/`, `recog/` là code thử nghiệm cũ, khung mới không dùng.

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
