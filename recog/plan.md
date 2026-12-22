# PoC: Recognition backend (VLX-Seek vs Qwen3-VL-4B)

## Verdict
Đáng làm như một **exploratory test**, không phải benchmark kết luận.
Nó trả lời đúng một câu hỏi: cùng một instance, cùng probe ảnh, cùng schema
— VLM general-purpose có hiểu instance tốt hơn VLX-Seek không?

## Điều chỉnh so với đề xuất ban đầu
1. **Không dùng Ollama trên Kaggle.** Dùng chính checkpoint HF
   `Qwen/Qwen3-VL-4B-Instruct` qua transformers (cùng stack torch 2.10/transformers 5.13
   đã có trong `vlx-test/.venv`). Tránh thêm daemon, dễ đo VRAM/latency và kiểm soát
   quantization (`--four-bit` = bitsandbytes NF4).
2. **Prompt tách objectness khỏi category.** Không hỏi "retail product" (thiên vị trên
   carton); hỏi "complete individual object" và cho `unknown`.
3. **Điền ground truth trước khi xem output model** (blind) vào `eval_sheet.csv`.
4. **Cùng một probe cho cả hai model**: context crop 25% + red box 2 px.
   VLX nhận thêm bbox list local; Qwen nhận prompt mô tả red box.
5. **Chạy tuần tự**, không concurrent; ghi latency từng request và peak VRAM của Qwen.

## Đã chuẩn bị
| File | Mục đích |
|---|---|
| `make_manifest.py` | chọn 24 instance tất định, 8 normal / 8 small / 8 ambiguous |
| `manifest.json` | danh sách instance (image, bbox, stratum, label_in, members) |
| `eval_sheet.csv` | bảng trống để điền GT rồi kết quả từng model |
| `recog_bench.py` | tạo probe + chạy backend `vlx` hoặc `qwen`, lưu `results.json` |
| `probe_example.png` | ví dụ probe đã tạo |

Manifest phân bố: test_0 9, test_3 5, test_1 4, test_2 2, vin_0 2, vin_1 2.

## Chạy trên Kaggle (khi tunnel hoạt động)
Chuẩn bị ảnh:
```bash
mkdir -p /root/work/data/bench
cp /root/work/data/sku110k/data/test_{0,1,2,3}.jpg /root/work/data/bench/
cp /root/work/data/web/vin_{0,1}.jpg /root/work/data/bench/
```
VLX (server đang chạy port 8766):
```bash
cd /root/work/vlx-test
env LD_LIBRARY_PATH=/usr/local/nvidia/lib64 CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python recog_bench.py --manifest manifest.json \
  --image-dir /root/work/data/bench --backend vlx --outdir /root/work/out/recog_vlx
```
Qwen (GPU1, tuần tự sau khi VLX xong):
```bash
env LD_LIBRARY_PATH=/usr/local/nvidia/lib64 CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python recog_bench.py --manifest manifest.json \
  --image-dir /root/work/data/bench --backend qwen \
  --model Qwen/Qwen3-VL-4B-Instruct --four-bit --outdir /root/work/out/recog_qwen
```

## Metrics
- Correct recognition (theo stratum).
- False confident recognition (hallucination): label sai nhưng confidence high.
- Unknown / uncertain rate.
- Fragment misclassification (`object_part` khi thực ra là single object).
- Latency/instance, peak VRAM.
- Carton subset: VLX từng 0/36 và 2/37, nên đây là failure case chính.

## Decision rule (chốt trước)
- **A**: Qwen nhận đúng nhiều case VLX bỏ sót, hallucination thấp → mở rộng Recognition thành nhiều backend.
- **B**: Qwen tốt hơn trên carton nhưng VLX tốt hơn trên kệ retail → giữ cả hai làm adapter.
- **C**: Qwen nhận nhiều hơn nhưng hallucinate nhiều / latency cao → chưa thay VLX.

## Caveats
- 24 instance là exploratory, không đủ để kết luận model nào tốt hơn.
- Red box là artifact; VLX vốn không được train với nó.
- VLX không trả `instance_integrity` → để trống, không tính là sai.
- Không đánh giá OCR/brand ở PoC này.
