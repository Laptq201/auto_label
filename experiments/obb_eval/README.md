# Đánh giá pipeline trên nhãn OBB

Công cụ đánh giá nhanh, không phải bộ GT đã kiểm chứng. Dữ liệu không nằm trong repo.

- `build_gt_obb.py`: đổi nhãn OBB (YOLO 4 góc) trong `yolo/yolo_organized/val_obb_sam` thành COCO polygon. Nhãn này do SAM2.1 sinh từ HBB, không do người gán.
- `viz_run.py`: vẽ GT và dự đoán. Xanh lá: GT khớp. Vàng: FN. Xanh dương: TP. Tím: FP.
- `per_image.py`: recall và precision từng ảnh, theo IoU mask 0,5.
- `size_ref_experiment.py`: so các cách tham chiếu cỡ của bước `shape` trên raw đã cache, chọn trên dev, báo cáo test.

Đường dẫn đang hardcode trên máy này (`/home/jovyan/auto_label_eval`, `/home/jovyan/yolo/yolo_organized`). Khi chạy ở máy khác, sửa các hằng số ở đầu file.
