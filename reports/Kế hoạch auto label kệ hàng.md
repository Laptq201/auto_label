# Biến mỗi phiên GPU thành một quyết định

Pipeline `auto_label` hiện tại (SAM3 text prompt → gộp mảnh → shelf heuristics → PoC VLM) **không thiếu model, mà thiếu thước đo và thiếu "bộ khung chạy"**: không có ground truth (GT) nào được chấm tự động, không có ngưỡng pass/fail viết sẵn, không có driver chạy liền một mạch, nên mỗi lần bật máy GPU chỉ ra được ảnh overlay để nhìn bằng mắt — và nhìn xong thì không biết bước kế tiếp. Về kỹ thuật, có ba lỗ hổng kỹ thuật lớn so với state of the art (cộng một lỗ hổng hạ tầng): (1) SAM3 chạy **một lượt trên cả ảnh** trong khi model bị **trần 200 object query ở độ phân giải 1008 px**, còn ảnh SKU-110K có trung bình **147,4 sản phẩm/ảnh** — tức là cấu trúc đã bị bão hoà trước khi bàn đến prompt; (2) nhánh recognition chỉ đo VLM prompting trên **24 instance**, cỡ mẫu cho khoảng tin cậy ±19 điểm, không đủ để chọn backend, và thiếu hẳn nhánh embedding retrieval vốn mạnh hơn rõ rệt cho SKU; (3) không có QC/eval/export: không có metric nào so với GT, `segments.json` dùng RLE cắt theo bbox nên không nạp được vào pycocotools/CVAT. Giải pháp là dồn toàn bộ việc "nghĩ" về phía trước: một danh sách SETUP làm xong ở máy local (git, refactor, driver, test chạy trên CPU, dữ liệu và weights trên Drive), rồi **một phiên Colab T4 duy nhất ~3 giờ, ước tính 3,3–3,6 compute unit (CU), trần cứng 5 CU** — dưới 3% số dư ~177 CU — chạy lưới biến thể segmentation trên ~30 ảnh SKU-110K có box GT, chấm điểm tự động ngay trên máy, chạy Qwen3-VL trên 120 instance phân tầng và trích embedding, rồi kết thúc bằng `summary.json` có sẵn trường `next_actions`. Sau phiên, một cây quyết định ánh xạ mọi kết quả có thể xảy ra sang đúng một việc tiếp theo.

## Bốn lỗ hổng biến mỗi phiên GPU thành ngõ cụt

### Segmentation: SAM3 bị trần cấu trúc trên kệ dày đặc

`pipeline/segment_text.py` chạy **một** text prompt (mặc định `"box"`) trên **toàn ảnh**, ngưỡng cố định 0,3, bỏ mask < 200 px, rồi gộp mảnh bằng union-find khi IoU > 0,3 hoặc IoM > 0,6 ([segment_text.py](/home/lapquang/code/auto_label/pipeline/segment_text.py)). Vấn đề đầu tiên là trần query: SAM3 dùng **Q=200 object query** mặc định ([SAM 3 paper](https://arxiv.org/html/2511.16719)), cấu hình HF `num_queries=200`, và model "được thiết kế để dùng ở 1008 px" ([HF SAM3 docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)). SKU-110K có trung bình **147,4 object/ảnh** ([SKU-110K, CVPR 2019](https://arxiv.org/pdf/1904.00853)). Khi mỗi sản phẩm vỡ thành 3–4 mảnh như dự án đã quan sát, số sản phẩm thực sự còn chỗ chỉ khoảng 50–70; các detection vượt trần bị mất lặng lẽ. Thêm vào đó, ảnh rộng ~3000 px bị thu nhỏ ~3× về 1008 px, nên sản phẩm rộng 60 px chỉ còn ~20 px ≈ 1,4 patch ViT — giải thích hợp lý cho việc sót vật nhỏ, mask vỡ và dính hàng xóm (suy luận, chưa đo). Công trình duy nhất công bố về SAM3 chia tile, **TileSAM3 (10/2026)**, xác nhận tiling "mở rộng trần detection" và tăng độ phân giải hiệu dụng ([arXiv 2610.39195](https://arxiv.org/abs/2610.39195v1)); SAHI báo cáo tới **+6,8 AP** chỉ nhờ sliced inference ([SAHI](https://github.com/obss/sahi)). Chưa có kết quả SAM3 nào công bố trên SKU-110K hay benchmark kệ hàng nào, nên mọi kỳ vọng phải được đo trong chính phiên này.

Vấn đề thứ hai là prompt. Pipeline chỉ dùng text, trong khi SAM3 hỗ trợ **exemplar box**: với 1 exemplar, COCO AP tăng từ **58,8 (text) lên 78,1 (text + image)**, và sau 3 click exemplar tăng **+21,6 cgF1** so với text thuần, bão hoà sau ~4 click ([SAM 3 paper](https://arxiv.org/html/2511.16719)). Transformers đã hỗ trợ `input_boxes` với nhãn dương/âm (âm để loại price tag, mép kệ) ([HF SAM3 docs](https://huggingface.co/docs/transformers/main/en/model_doc/sam3)). Prompt `"box"` còn rủi ro trên kệ vì khớp cả mặt thùng carton, hộp kệ và ô giá. Roboflow khi tích hợp SAM3 cho auto-label yêu cầu **thử prompt và ngưỡng theo từng prompt trên vài ảnh trước khi chạy batch** ([Roboflow changelog](https://docs.roboflow.com/reference/changelog/changelog/november-2025/auto-label-data-with-sam-3)) — bước hiệu chỉnh mà dự án đang bỏ qua.

Vấn đề thứ ba là thuật toán gộp mảnh. Union-find có tính bắc cầu: A~B và B~C thì gộp cả A, B, C dù A và C là hai sản phẩm cạnh nhau — đúng kiểu lỗi trên kệ chật. IoM > 0,6 cũng nuốt một mảnh nhỏ vào hàng xóm chỉ vì chồng lấn ở biên. Bài SKU-110K cho thấy NMS thường vỡ trong cảnh chật và cách gộp có hiểu biết về cảnh (EM-Merger) nâng AP từ **0,413 lên 0,482**, giảm MAE đếm từ **24,96 xuống 14,52** ([SKU-110K](https://arxiv.org/pdf/1904.00853)). Hướng tốt hơn là phòng hơn chữa: tile để vật to lên, exemplar để model hiểu "nguyên gói" chứ không phải "mặt nhãn", rồi mới gộp tham lam theo score với điều kiện IoS và kích thước so với median sản phẩm trong cùng dải kệ, không bắc cầu, không cho một mask vắt qua hai dải kệ.

### Recognition: đo sai nhánh và với cỡ mẫu quá nhỏ

PoC hiện so VLX-Seek với Qwen3-VL-4B trên 24 instance (8 normal / 8 small / 8 ambiguous), một kiểu probe (crop 25% + khung đỏ), nhãn 5 lớp `bottle|can|box|product|unknown` ([recog/plan.md](/home/lapquang/code/auto_label/recog/plan.md)). Với n=24, khoảng tin cậy Wilson 95% rộng khoảng **±19 điểm**, mỗi tầng n=8 rộng **±29 điểm** (50% → 21,5–78,5%); kiểm định McNemar cặp chỉ có ý nghĩa nếu một model thắng **≥6–0 hoặc ≥8–1** trên các item bất đồng (tính theo [Wilson interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval) và [McNemar](https://en.wikipedia.org/wiki/McNemar%27s_test)). Nói cách khác, quy tắc A/B/C trong plan.md gần như không thể phân định được ở n=24 — đó là một nguyên nhân của cảm giác "test xong không biết làm gì". Muốn phân biệt chênh lệch ~10 điểm giữa hai backend cần **~150–250 item ghép cặp**; cho quyết định go/no-go cần **≥100 item, ≥30 mỗi tầng**.

Quan trọng hơn, nhánh đang thử là nhánh yếu nhất cho nhận dạng SKU. Trên MIMEX (28 lớp sản phẩm bán lẻ), CLIP zero-shot bằng text chỉ đạt **44,4–49,0% top-1**, còn prototype embedding ảnh đạt **91,7%** và k-NN **93,9%** ([MIMEX](https://arxiv.org/html/2409.14963v1)). Một khảo sát 190 encoder trên grocery SKU retrieval cho thấy model tốt nhất đạt **94,5% Recall@5 nhưng Recall@1 thấp hơn 17,5 điểm** — embedding tách tốt danh mục nhưng xếp hạng SKU gần giống nhau kém ([arXiv 2605.18029](https://arxiv.org/abs/2605.18029)); vì vậy thiết kế đúng là retrieve-then-rerank, như PRISM lấy top-35 từ SigLIP rồi rerank cục bộ ([PRISM](https://arxiv.org/html/2509.14985v1)). Kiểu probe cũng là biến số: khung đỏ thô kém hơn **làm mờ ngoài mask** (+3,0–4,6 điểm trung bình) ([FGVP](https://arxiv.org/abs/2306.04356)), và đổi màu marker đỏ sang xanh có thể đảo ngược bảng xếp hạng model ([VPBench fragility](https://arxiv.org/abs/2512.17875)). Kết luận thực dụng: VLM chỉ nên lo **objectness + loại bao bì + chữ đọc được**; danh tính SKU thuộc về embedding k-NN; segment không khớp gallery được **gom cụm và để người đặt tên một lần**, không bị coi là lỗi.

Có một ràng buộc vận hành: backend `vlx` cần `probe.py` và VLX server — hai file chỉ tồn tại trên Kaggle — nên **không chạy được trên Colab hôm nay** ([codebase audit](/home/lapquang/code/auto_label/README.md)). Phần cứng T4 không có bf16 nhanh và không hỗ trợ FlashAttention-2 ([flash-attention](https://github.com/Dao-AILab/flash-attention)), nên phải dùng fp16 + `sdpa`, khác với khuyến nghị bf16/FA2 trên model card ([Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)). Lượng tử INT4 bitsandbytes trên Qwen3-VL-2B giảm VRAM **4,06 → 2,13 GB** nhưng **chậm hơn 56% mỗi token** ([arXiv 2607.08029](https://arxiv.org/pdf/2607.08029)), nên NF4 không phải mặc định tốt trên T4 15 GB. Chưa có số đo công khai nào về latency Qwen3-VL trên T4 — phiên này phải tự đo.

### QC, review và export: không có vòng khép kín

Không có script nào so output với GT. Chuẩn hiện hành là đánh giá kiểu COCO, nhưng pycocotools mặc định **maxDets = [1, 10, 100]** ([cocoeval.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/cocoeval.py)) — trên kệ ~150 sản phẩm/ảnh, recall bị cắt trần lặng lẽ; SKU-110K vì thế báo cáo **AR300** và **MAE/RMSE đếm** ([SKU-110K](https://ar5iv.arxiv.org/html/1904.00853)). Nghiên cứu auto-label của Voxel51 cho thấy **recall dự báo chất lượng huấn luyện về sau tốt hơn precision hay F1**, và ngưỡng confidence thấp (**0,2**) cho mAP50 downstream tốt nhất ở 9/11 cặp dataset–model ([arXiv 2506.02359](https://arxiv.org/html/2506.02359)) — nghĩa là nên chạy SAM3 ở ngưỡng thấp, lưu score, rồi quét ngưỡng offline trên CPU thay vì cố định 0,3.

Định dạng hiện tại cũng chặn mọi công cụ: `rle` trong `segments.json` là danh sách counts **không nén, column-major, tương đối với crop bbox**, và bbox là **xyxy** trong khi COCO dùng xywh. `loadRes` của pycocotools "chỉ hỗ trợ compressed RLE" cho file kết quả ([coco.py](https://raw.githubusercontent.com/cocodataset/cocoapi/master/PythonAPI/pycocotools/coco.py)); GT có `iscrowd=1` bị COCOeval bỏ qua, làm phồng metric; brush RLE của Label Studio là định dạng row-major, bit-packed RGBA hoàn toàn khác ([brush.py](https://raw.githubusercontent.com/HumanSignal/label-studio-sdk/master/src/label_studio_sdk/converter/brush.py)). CVAT nhập được COCO 1.0 có mask ([CVAT COCO](https://docs.cvat.ai/docs/dataset_management/formats/format-coco/)), nên là công cụ review phù hợp nhất khi cần round-trip mask; FiftyOne dùng để phân loại lỗi qua evaluation patches TP/FP/FN ([FiftyOne eval](https://docs.voxel51.com/user_guide/evaluation/detections.html)). Pre-annotation tiết kiệm từ **~25%** (VISOR, cấp instance) đến **~78%** (công nghiệp) thời gian gán nhãn ([VISOR](https://arxiv.org/pdf/2209.13064); [arXiv 2606.19934](https://arxiv.org/html/2606.19934)) — biên độ đủ rộng để phải tự đo thay vì giả định.

### Hạ tầng chạy: mọi chi phí nằm ở khâu chuẩn bị, không ở GPU

Repo chưa phải git, không có test, không có driver; mỗi script xử lý một ảnh và **nạp lại SAM3 3,4 GB mỗi lần gọi** (~65 s từ Drive), nên 6 ảnh × (product + shelf) = 12 lần nạp ≈ 13 phút lãng phí. `make_manifest.py` đọc đường dẫn cứng `/tmp/opencode/...` đã bị xoá và sẽ `IndexError` khi rỗng; `recog_bench.py` chỉ ghi kết quả ở cuối, không resume ([codebase audit](/home/lapquang/code/auto_label/recog/make_manifest.py)). Logic tiling từng cho ra segment tốt trên SKU-110K nằm trong `run10.py` — file chỉ có trên Kaggle. Kinh nghiệm từ camera-2d-layout là bằng chứng rõ nhất: một job SAM3 thực chất chỉ tốn **0,23 CU**, nhưng cả phiên T4 tốn **~1,8 CU** vì setup, chờ, poll ([progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md)). Tiền không phải ràng buộc — T4 ~**1,15–1,19 CU/giờ** ([Flavio Copes](https://flaviocopes.com/google-colab); [McCormick](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)) — ràng buộc là sự chú ý của con người: mỗi VM mới cần **một lần chạm consent Drive** trong ~2 phút, và VM bị xoá thì mất toàn bộ state cục bộ ([AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md); [Colab FAQ](https://research.google.com/colaboratory/faq.html)).

## Bảng vấn đề → giải pháp

| # | Vấn đề | Giải pháp | Làm ở đâu |
|---|---|---|---|
| P1 | SAM3 một lượt, trần 200 query, ảnh bị thu ~3× | Tiling ~1008 px gốc, overlap 0,2 + pass toàn ảnh cho vật lớn; gộp cross-tile bằng GREEDYNMM/IoS, bỏ bản sao chạm biên tile | Code local, chạy trong phiên |
| P2 | Chỉ text prompt, prompt `"box"` chưa kiểm chứng | Ensemble prompt (`product`, `box`, `bottle`, `package`) + mask-NMS; exemplar box từ 3 mask điểm cao nhất, box âm cho price tag | Code local, chạy trong phiên |
| P3 | Ngưỡng 0,3 cố định, không hiệu chỉnh | Chạy ở ngưỡng 0,1, lưu score; quét ngưỡng offline trên CPU với box GT | Trong phiên (CPU stage) |
| P4 | Union-find bắc cầu, không có ràng buộc hình học | Greedy theo score, IoS ≥ 0,75, union bbox ≤ 1,3× median dải kệ, cấm vắt qua 2 dải | Code + unit test local |
| P5 | Không có GT, không có metric | `eval_seg.py`: mask→bbox so với box GT SKU-110K, IoU 0,5, maxDets 300, recall, precision, count MAE, duplicate/fragment/merge rate | Code local, chạy trong phiên |
| P6 | Recognition n=24, một probe, thiếu retrieval | Tầng 0 smoke 24; tầng 1 = 120 instance (4 tầng × 30, có carton), 3 kiểu probe; nhánh embedding SigLIP2/DINOv3 + HDBSCAN | Code local, chạy trong phiên, chấm sau phiên |
| P7 | GT recognition có thể bị nhiễm bởi output | Chạy Qwen trong phiên nhưng **không mở `results.jsonl`** tới khi `eval_sheet.csv` đã điền và khoá sha256 | Quy trình |
| P8 | Không export được, không review được | `export_coco.py`: crop-RLE → full-image compressed RLE, xywh, `iscrowd=0`; round-trip test; zip COCO 1.0 cho CVAT | Code + test local |
| P9 | Không driver, nạp lại model, không resume | `colab/run_session.py`: nạp mỗi model một lần, `DONE`/`ERROR.txt` mỗi item, `progress.jsonl` trên Drive, ETA + ngân sách thời gian, `summary.json` + `next_actions`, sentinel `RUN_DONE` | Code local |
| P10 | VLX chỉ chạy được trên Kaggle | Chép `probe.py`/`vlx_server.py`/`run10.py` vào git nếu lấy được; nếu không, hoãn so sánh VLX và đánh giá Qwen theo ngưỡng tuyệt đối | Setup |

## SETUP: mọi việc phải xong trước khi bật máy GPU

Nguyên tắc: **không debug code trên VM GPU**. Mọi bước dưới đây có tiêu chí "xong khi" kiểm tra được trên máy local; chỉ khi cả cổng Go/No-Go cuối bảng đều xanh mới chạy `colab new`. Mẫu chạy job sao chép từ camera-2d-layout: tar `src` → `colab upload` → `nohup bash session.sh > /content/run.log 2>&1 &` → poll đuôi log bằng `colab exec` → sentinel → `colab download` → `colab stop` → `colab usage` ([AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md); [colab_sam3_t4.sh](/home/lapquang/code/camera-2d-layout/scripts/colab_sam3_t4.sh)).

| Bước | Việc | Xong khi | Ước lượng |
|---|---|---|---|
| S1 | `git init`, commit trạng thái hiện tại; thử lấy `run10.py`, `probe.py`, `vlx_server.py` từ Kaggle `/root/work/vlx-test/` vào `legacy/` | `git log` có commit; ghi rõ trong README file nào lấy được, file nào không | 0,5 h |
| S2 | Tách `common.py`: `rle_encode/decode`, `load_sam3(path, device)`, `font_for`, `label_at`; biến `segment_text`/`shelf_segment` thành hàm `segment(model, proc, img, prompts, boxes=None, threshold=0.1)` | Script cũ vẫn chạy được qua CLI; không còn code copy-paste ở 5 file | 2 h |
| S3 | `pipeline/tiling.py`: lưới tile + pass toàn ảnh, gộp GREEDYNMM theo IoS, bỏ bản sao chạm biên trong | Unit test: 1 vật nằm giữa 2 tile → đúng 1 output | 2 h |
| S4 | `pipeline/merge.py`: thay union-find bằng greedy có ràng buộc (IoS ≥ 0,75, kích thước ≤ 1,3× median dải, cấm vắt 2 dải) | Unit test: chuỗi A–B–C sát nhau không bị gộp thành một; 3 mảnh dọc của 1 gói được gộp | 1,5 h |
| S5 | Exemplar: chọn 3 mask điểm cao nhất của pass text làm `input_boxes` dương; box âm tuỳ chọn | Chạy được với model stub trên CPU | 1 h |
| S6 | `eval/eval_seg.py`: đọc box GT SKU-110K, mask→bbox, ma trận IoU, recall/precision@0,5, AP50/AP@[.5:.95] với maxDets 300, count MAE, duplicate/fragment/merge rate, quét ngưỡng score; in bảng cổng PASS/REVIEW/FAIL | Test trên fixture tổng hợp cho đúng số đã tính tay | 3 h |
| S7 | `eval/qc_nogt.py`: suspicion score mỗi ảnh (outlier diện tích/tỉ lệ theo dải, mask nhiều thành phần liên thông, cặp IoM > 0,5, mask > 2% ảnh, tỉ lệ score < 0,3) | Chạy trên fixture, xuất `qc.csv` | 1,5 h |
| S8 | `export/export_coco.py`: crop-RLE → canvas H×W → `mask.encode(np.asfortranarray)` → `.decode('ascii')`, xywh, `iscrowd=0`, file GT và file results riêng | Test round-trip pixel-equal; `COCO.loadRes` chấp nhận | 1,5 h |
| S9 | Sửa `make_manifest.py`: `--sources <run_dir>`, 4 tầng × 30 (normal, small, ambiguous/group, carton), seed có tác dụng, chặn pool rỗng; `eval_sheet.csv` có 4 cột GT: `objectness`, `package_type`, `brand_sku_if_readable`, `human_recognizable` | Test xác định (cùng seed → cùng manifest) | 1,5 h |
| S10 | Sửa `recog_bench.py`: ghi `results.jsonl` từng item + resume theo id; 3 kiểu probe (khung đỏ trên context crop, crop chặt không marker, blur ngoài mask); fp16 + `attn_implementation="sdpa"`; `max_pixels` có giới hạn; upscale crop nhỏ; `max_new_tokens=128`; `reset_peak_memory_stats` sau khi nạp; đo TTFT riêng; chặn n=0 | Chạy với backend `stub` trả JSON giả | 2 h |
| S11 | `recog/embed_cluster.py`: SigLIP2 (+ DINOv3 nếu kịp) embedding mọi segment, HDBSCAN, xuất contact sheet theo cụm | Chạy trên CPU với 20 crop | 1,5 h |
| S12 | `jobs.json`: run_id, danh sách ảnh, biến thể V0–V4, ngưỡng, stage bật/tắt, ngân sách phút mỗi stage, thứ tự ưu tiên ảnh | Driver đọc được, validate schema | 0,5 h |
| S13 | `colab/run_session.py` + `colab/session.sh`: nạp mỗi model một lần, `DONE`/`ERROR.txt`, `progress.jsonl` trên Drive, đo s/forward sau 3 ảnh để tính ETA và tự cắt số ảnh khi vượt ngân sách, `VERSION.json` (git hash + cờ dirty), `summary.json` có `next_actions`, `|| echo XFAIL` mỗi bước, `timeout` mỗi bước, `RUN_DONE <run_id>` | **Dry-run trên CPU với model stub, 2 ảnh, chạy hết các stage ra `summary.json` hợp lệ** | 3 h |
| S14 | `requirements-colab.txt` ghim phiên bản (transformers, accelerate, pycocotools, hdbscan, open_clip/transformers SigLIP2) | `pip install` sạch trong venv local | 0,5 h |
| S15 | Dữ liệu trên Drive: `MyDrive/auto_label/data/bench/` gồm ~30 ảnh test SKU-110K đa dạng (+ file annotation box tương ứng), `vin_0/1.jpg`, `data_manifest.json` có sha256 | Manifest khớp hash; nếu ảnh chỉ có trên Kaggle thì một job CPU Colab (~0,08 CU/h) tải SKU-110K, chọn ảnh, ghi lên Drive | 1 h người + job CPU |
| S16 | Weights: xác nhận SAM3 tại `MyDrive/c2d_results/hf_weights/sam3`; Qwen3-VL-4B (~9 GB, không gated) tải sẵn vào `MyDrive/auto_label/hf_weights/` trong cùng job CPU ở S15, hoặc tải trực tiếp từ HF trong phiên song song với stage SAM3 | File config + safetensors có mặt | trong job S15 |
| S17 | `pytest` toàn bộ trên CPU | Xanh hết | — |

**Cổng Go/No-Go trước khi bật T4:** `pytest` xanh; `git status` sạch và tarball được tạo từ commit; dry-run S13 ra `summary.json` hợp lệ; `data_manifest.json` khớp hash trên Drive; `colab usage` còn ≥ 10 CU; không có VM nào đang chạy trong `colab sessions`; người dùng có mặt ở **10 phút đầu** để chạm consent Drive. Thiếu bất kỳ mục nào thì không bật máy. Tổng khối lượng setup khoảng **25–30 giờ công**, phần lớn là viết test và eval — đó chính là phần biến phiên GPU thành quyết định.

## Một phiên Colab T4 duy nhất: lịch chạy và chi phí

Thứ tự stage được sắp để các bước GPU chạy liền nhau và mỗi stage có ngân sách phút; driver tự cắt ảnh theo thứ tự ưu tiên trong `jobs.json` khi ETA vượt ngân sách, để phiên không bao giờ kéo dài vô hạn. Tốc độ SAM3 trên T4 là điểm bất định lớn nhất: số đo duy nhất là **6 ảnh ≈ 145 s bao gồm ~65 s nạp model** ([progress.md](/home/lapquang/code/camera-2d-layout/docs/progress.md)), tức ~13 s/ảnh mà chưa rõ bao nhiêu prompt mỗi ảnh. Lịch dưới đây dùng giả định thận trọng ~5–10 s mỗi lượt forward và được driver hiệu chỉnh lại sau 3 ảnh đầu.

| Mốc | Stage | Nội dung | Ngân sách | Thiết bị |
|---|---|---|---|---|
| T+0 | Khởi động | `colab new -s al --gpu T4`; upload tarball + `jobs.json`; `drivemount` (người chạm consent); `colab install -r requirements-colab.txt`; copy SAM3 Drive → `/content/models`; bắt đầu tải Qwen ở nền | 15 phút | — |
| T+15 | G1 shelf | `shelf_segment` trên 30 ảnh SKU-110K + 2 ảnh vin | 10 phút | GPU |
| T+25 | G2 lưới biến thể segmentation | V0 baseline (1 lượt, `"box"`, merge cũ); V1 ensemble 4 prompt 1 lượt; V2 tiling + `"product"` (hoặc prompt tốt nhất của V1 trên 5 ảnh đầu) + merge mới; V3 = V2 + exemplar. Tất cả ở ngưỡng 0,1, lưu score | 75 phút | GPU |
| T+100 | C1 chấm segmentation | `eval_seg.py` cho V0–V3 + quét ngưỡng; `shelf_bands` trên biến thể tốt nhất; `qc_nogt.py`; `export_coco.py` + round-trip | 10 phút | CPU trên cùng VM |
| T+110 | C2 manifest | `make_manifest.py` 120 instance từ biến thể tốt nhất (carton từ `vin_0/1`) + 24 instance smoke | 2 phút | CPU |
| T+112 | G3 recognition | Qwen3-VL-4B fp16: smoke 24 → nếu đạt cổng R0 thì 120 × 3 probe = 360 lượt; NF4 chỉ trên 24 để đo VRAM/latency | 40 phút | GPU |
| T+152 | G4 embedding | SigLIP2 (+DINOv3) toàn bộ segment, HDBSCAN | 10 phút | GPU |
| T+162 | Đóng phiên | `summary.json`, contact sheet, `RUN_DONE`; `colab download` các file nhỏ; `colab log -o session.md`; `colab stop`; `colab usage` | 8 phút | — |

**Tổng ~2 giờ 50 phút, ước tính 3,3–3,6 CU ở 1,15–1,19 CU/giờ; đặt trần cứng 5 CU (~4,2 giờ)**, tức dưới 3% số dư ~177 CU. Mọi output ghi trực tiếp vào `MyDrive/auto_label_runs/<run_id>/` nên VM chết giữa chừng chỉ mất item đang chạy; chạy lại `session.sh` sẽ bỏ qua mọi item có `DONE`. VRAM: SAM3 fp16 và Qwen3-VL-4B fp16 (~9,7 GB weights theo ước tính, [Spheron](https://www.spheron.network/tools/gpu-recommender/Qwen/Qwen3-VL-4B-Instruct/)) chỉ vừa 15 GB của T4 nếu chạy tuần tự với `del model; torch.cuda.empty_cache()` giữa các stage. Khi GPU bận, `colab exec` có thể báo "Connection was lost" sau ~10 s — VM vẫn sống, chỉ cần đọc lại log ([AGENTS.md](/home/lapquang/code/camera-2d-layout/AGENTS.md)). Timeout khi idle của Colab không được công bố chính thức ([Colab FAQ](https://research.google.com/colaboratory/faq.html)); poll mỗi 5–10 phút vừa để theo dõi vừa giữ kernel hoạt động. Phiên này cố ý chạy thêm CPU stage trên cùng VM T4 thay vì mở VM CPU riêng, vì mở VM mới tốn thêm một lần consent — đắt hơn vài phút T4.

## TEST plan: mỗi phép thử có ngưỡng và hành động định sẵn

Ngưỡng segmentation lấy theo các mốc có nguồn — SA-1B 94% mask IoU > 0,9 sau hiệu chỉnh chuyên nghiệp ([SAM paper](https://ar5iv.labs.arxiv.org/html/2304.02643)), đồng thuận người–người ~0,90 IoU ([VISOR](https://arxiv.org/pdf/2209.13064)), SKU-110K SOTA box AP50 ~0,91–0,93 và MAE đếm ~10% ([DenseDet](https://github.com/Media-Smart/SKU110K-DenseDet); [SKU-110K](https://arxiv.org/pdf/1904.00853)) — nhưng bản thân các con số pass/fail là **đề xuất của dự án**, không phải chuẩn ngành, và phải được hiệu chỉnh sau vòng GT đầu tiên. Vì GT của SKU-110K chỉ có box, mọi test segmentation trong phiên đo "tìm đúng vật chưa" (mask→bbox); độ khít mask được đo sau phiên trên 10 ảnh vẽ mask tay.

| Test | Chạy gì | Metric | PASS | REVIEW | FAIL | Hành động |
|---|---|---|---|---|---|---|
| T0 Hạ tầng | Toàn bộ driver | Item lỗi / tổng; `RUN_DONE` có mặt | 0 lỗi | ≤ 5% lỗi, có `ERROR.txt` | Không ra `RUN_DONE` | FAIL → sửa local, thêm test tái hiện, chạy lại `session.sh` (resume) ở phiên sau |
| T1 Tiling có giúp không | V2 so với V0 | Recall@0,5 với maxDets 300 | V2 − V0 ≥ +10 điểm | +3 đến +10 | < +3 | PASS → tiling thành mặc định; FAIL → thu nhỏ tile hoặc chia theo dải kệ ở vòng sau |
| T2 Exemplar có giúp không | V3 so với V2 | Recall@0,5 và precision@0,5 | Recall +3 điểm mà precision không giảm > 2 | ±3 | Precision giảm > 5 | Quyết định giữ/bỏ exemplar trong cấu hình mặc định |
| T3 Chất lượng tìm sản phẩm | Biến thể tốt nhất, ngưỡng tối ưu từ quét | Recall@0,5 | ≥ 0,95 | 0,85–0,95 | < 0,85 | Xem cây quyết định nhánh S |
| T4 Rác | Như T3 | Precision@0,5 | ≥ 0,90 | 0,80–0,90 | < 0,80 | REVIEW → siết lọc hình học/dải kệ, không tăng ngưỡng score |
| T5 Đếm | Như T3 | Median sai số đếm tương đối mỗi ảnh | ≤ 5% | 5–10% | > 10% | FAIL → kiểm tra duplicate/fragment rate để biết lỗi do merge hay do sót |
| T6 Merge | Như T3 | Duplicate rate; fragment + merge rate | ≤ 2%; ≤ 3% | 2–5%; 3–8% | > 5%; > 8% | FAIL → chỉnh IoS/size gate trong `merge.py` trên CPU bằng chính output đã lưu, không cần GPU |
| T7 Dải kệ | `shelf_bands` trên 32 ảnh | % ảnh có ≥ 2 shelf line; % sản phẩm `shelf_id=None`; % mask vắt qua 2 dải | ≥ 90%; ≤ 5%; ≤ 2% | 75–90%; 5–15% | < 75%; > 15% | FAIL → thêm fallback `shelf_lines.py` (projection) vào `shelf_bands` |
| T8 Export | `export_coco.py` trên mọi output | Round-trip pixel-equal; `loadRes` chấp nhận | 100% | — | Bất kỳ lỗi nào | FAIL chặn bước review CVAT; sửa local |
| R0 Smoke VLM | Qwen fp16 trên 24 | JSON hợp lệ; OOM; p50/p95 latency; peak VRAM | JSON ≥ 95%, không OOM | 85–95% | < 85% hoặc OOM | FAIL → driver bỏ R1, vẫn chạy G4; sửa parser local |
| R1 Nhận dạng loại bao bì (chấm sau khi khoá GT) | Qwen fp16 × 120 × 3 probe | Accuracy `package_type` (chỉ trên item `human_recognizable=yes`) với Wilson CI; tầng carton riêng; tỉ lệ confident-wrong; độ chênh giữa 3 probe | Tổng ≥ 80% với cận dưới CI ≥ 70%; carton ≥ 70%; confident-wrong cận trên < 10% | Tổng 65–80% | < 65% hoặc confident-wrong cận trên ≥ 15% | Xem cây quyết định nhánh R |
| R2 Objectness | Như R1 | Accuracy cột `objectness` (single/part/multiple/background) | ≥ 80% | 65–80% | < 65% | PASS → dùng VLM làm verifier cho residue nghi ngờ của `qc_nogt` |
| R3 Embedding | SigLIP2/DINOv3 + HDBSCAN | Độ tinh khiết cụm, chấm bằng mắt trên 20 cụm ngẫu nhiên sau phiên | ≥ 90% | 75–90% | < 75% | PASS → xây gallery 5–10 shot/SKU cho k-NN |
| R4 Chi phí VLM | Như R0 | p95 latency mỗi probe; NF4 vs fp16 | Ghi nhận | — | — | Dùng để ước lượng chi phí gán nhãn 10k ảnh |

Hai điều kiện quy trình đi kèm R1: GT được điền **mù** (thứ tự trộn, không thấy output model), 20–30% item do người thứ hai gán độc lập để tính Cohen's κ, và `eval_sheet.csv` được khoá bằng sha256 trước khi chạy `metrics_recog.py`. Nếu có VLX (S1 thành công), quy tắc A/B/C trong plan.md được chấm bằng McNemar trên item ghép cặp với ngưỡng định trước: một backend thắng khi p < 0,05 và confident-wrong không vượt cận 10%; nếu không có VLX, R1 đánh giá Qwen theo ngưỡng tuyệt đối trong bảng.

## Cây quyết định sau phiên: luôn có đúng một việc tiếp theo

Ngay khi tải `summary.json` về, đọc trường `next_actions` (driver tự điền theo bảng trên), rồi đi theo cây dưới đây. Việc thủ công sau phiên gồm điền GT mù cho 120 instance (~40 phút ở ~20 s/item), chấm 20 cụm embedding (~10 phút) và vẽ mask tay 10 ảnh trong CVAT để đo độ khít mask.

```
summary.json
├─ T0 FAIL (không RUN_DONE / lỗi > 5%)
│   └─ Sửa local + thêm test tái hiện → chạy lại session.sh (resume theo DONE). Không thay đổi gì khác.
│
├─ Nhánh S (segmentation, dựa trên T3–T6 của biến thể tốt nhất)
│   ├─ Tất cả PASS
│   │   └─ Chạy toàn bộ dữ liệu (batch lớn) → qc_nogt chọn 5–10% ảnh nghi ngờ + 5–10% ngẫu nhiên
│   │      → CVAT review → đo thời gian sửa/ảnh → bắt đầu distill sang YOLO-seg/YOLOE.
│   ├─ Có REVIEW, không FAIL
│   │   └─ Export ảnh REVIEW sang CVAT (COCO 1.0) → sửa tay 20–30 ảnh → thành GT mask
│   │      → tinh chỉnh merge/ngưỡng trên CPU bằng output đã lưu → phiên sau: chỉ chạy lại biến thể đã chỉnh.
│   ├─ T3 FAIL nhưng T1 PASS (tiling giúp mà vẫn thiếu)
│   │   └─ Phiên sau: tile theo dải kệ + tile nhỏ hơn; hoặc fine-tune SAM3 few-shot trên 10–30 ảnh đã sửa
│   │      (RF100-VL 15,2 → 36,5 AP với 10-shot).
│   └─ T3 FAIL và T1 FAIL (zero-shot SAM3 không đủ cho kệ dày)
│       └─ Chuyển sang hybrid: detector huấn luyện trên SKU-110K (~58–60 AP) cho box
│          → SAM3/SAM2 box prompt cho mask. Phiên sau = train detector + chạy hybrid + cùng eval_seg.
│
├─ Nhánh R (recognition, sau khi khoá GT)
│   ├─ R0 FAIL → sửa parser/prompt local; R1 chạy ở phiên kế (chỉ G3, ~45 phút).
│   ├─ R1 PASS → Qwen-4B fp16 là labeler loại bao bì + verifier objectness (nếu R2 PASS);
│   │            chọn probe tốt nhất làm mặc định; ghép vào pipeline sau qc_nogt.
│   ├─ R1 REVIEW → thử Qwen3-VL-8B NF4 hoặc probe tốt nhất + upscale crop nhỏ trên cùng 120 item;
│   │              giữ GT đã khoá để so sánh cặp.
│   └─ R1 FAIL → VLM chỉ dùng cho objectness; loại bao bì/SKU chuyển hẳn sang nhánh embedding.
│
└─ Nhánh E (embedding)
    ├─ R3 PASS → người đặt tên cụm một lần → gallery k-NN → đo top-1/top-5 ở phiên sau, rerank bằng VLM/OCR.
    └─ R3 FAIL → thử DINOv3 thay SigLIP2 / mask-blur trước khi embed; chấm lại trên CPU, không cần GPU.
```

Có hai điểm bất định cần nói thẳng. Ngưỡng pass/fail trong bảng chưa được hiệu chỉnh trên dữ liệu thật của dự án, nên sau vòng GT đầu tiên cần xem lại các ngưỡng thay vì coi chúng là luật cứng. Và ~30 ảnh SKU-110K không đại diện cho ảnh kệ thực tế của dự án (ví dụ thùng carton Vinamilk), nên một PASS trên SKU-110K là điều kiện cần, chưa phải bằng chứng đủ — 2 ảnh `vin` chỉ cung cấp tín hiệu định tính cho tới khi có GT riêng.

## Kết luận

Cảm giác "bật máy, test xong không biết làm gì" không phải do thiếu thời gian GPU mà do thứ tự công việc bị đảo: hiện tại phần suy nghĩ (chọn metric, ngưỡng, quyết định cho từng kết quả) diễn ra *sau* khi máy đã bật, trong khi nó rẻ nhất khi làm trước, trên CPU local. Với giá ~1,2 CU/giờ và số dư ~177 CU, ngân sách thực sự khan hiếm là các lần chạm consent và sự chú ý của người dùng; vì vậy giá trị của kế hoạch nằm ở chỗ một phiên duy nhất trả về đủ con số để mọi nhánh của cây quyết định đều có thể đi tiếp mà không cần bật lại máy chỉ để "xem thử".

Về kỹ thuật, thay đổi đáng giá nhất không phải đổi model mà là đổi cách đặt câu hỏi: hỏi "SAM3 có tìm đủ sản phẩm khi được chia tile hay không" bằng recall trên box GT có sẵn, và hỏi "VLM nên lo phần nào" thay vì "VLM có nhận ra SKU không". Nếu zero-shot SAM3 vẫn thiếu sau khi đã tile, kết quả đó cũng là một quyết định rõ ràng — chuyển sang hybrid detector + SAM — chứ không còn là một ngõ cụt.
