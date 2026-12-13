# CreditLens · Kế hoạch triển khai MVP

**Nguồn model.** CLI mặc định và FastAPI dùng chung `models/mlp_pipeline.joblib`. Train trên 20.000 hồ sơ của dataset gốc. Chia 16.000 dòng để train và chọn ngưỡng bằng dự đoán ngoài fold, 4.000 dòng để đánh giá, sau đó fit lại trên toàn bộ 20.000 dòng. Synthetic chỉ dùng làm input mẫu và kiểm thử.

**Chạy local.** Nếu chưa có artifact tin cậy, đặt bản CSV gốc trong `data/` và chạy `uv run python main.py train`. Chạy `npm ci --prefix frontend`, `npm run build --prefix frontend`, rồi `uv run uvicorn api.main:app --no-access-log`. Xem [README](README.md#quick-start) để kiểm tra từng bước. Không đưa CSV gốc hoặc artifact lên Git.

[PRD](docs/PRD.md) quy định hành vi và tiêu chí nghiệm thu. [DESIGN](DESIGN.md) quy định giao diện tiếng Anh. [Architecture](docs/architecture.md) mô tả API và luồng dữ liệu. [Data dictionary](docs/data_dictionary.md) quy định trường dữ liệu và đơn vị.

Đã kiểm tra 5 phase và phần mở rộng Model Insights trên máy local. Xem kết quả kiểm thử bên dưới. Ngoài phạm vi MVP gồm tài khoản, database, lịch sử lâu dài, Policy Lab, SHAP và huấn luyện trên trình duyệt.

## Nền tảng hiện có

- [x] CLI huấn luyện MLP, lưu pipeline và threshold bằng Joblib, chấm điểm DataFrame và CSV.
- [x] Có 5.000 hồ sơ giả lập có nhãn dành riêng cho test, 250 hồ sơ làm input mẫu và bộ [test Python](tests/).
- [x] Có [benchmark 10 model](results/metrics/) và [kết quả so sánh feature](results/refit_comparison.csv).

## Phase 1 · FastAPI và hợp đồng dữ liệu

- [x] Tạo `api/main.py`, `api/schemas.py` và ví dụ JSON từ dữ liệu giả lập. Thêm FastAPI, Pydantic, ASGI server và dependencies cho test. Cập nhật `uv.lock`.
- [x] Tải một artifact tin cậy mỗi worker khi khởi động. Đối chiếu SHA-256 và số dòng train với dataset gốc. Không dùng model giả lập dự phòng. Kiểm tra schema và threshold, tạo version từ hash của artifact. Test thiếu file và artifact lỗi.
- [x] Trong [src/inference.py](src/inference.py), tách phần chấm điểm để CLI và API dùng chung với model đã tải. Lấy indicator từ transformer đã fit trước bước scaling khi cần.
- [x] Dùng Pydantic và schema Python để kiểm tra đủ 8 khóa. Chỉ cho phép null ở `income`, `years_employed`, `account_balance`. Trả HTTP 422 kèm vị trí dòng và trường lỗi, từ chối toàn bộ batch sai.
- [x] Triển khai và kiểm thử từng endpoint dưới đây. Công bố request, response và ví dụ qua OpenAPI.

| Endpoint | Kết quả cần kiểm tra |
|---|---|
| `GET /api/health` | Chỉ báo sẵn sàng khi model hợp lệ |
| `GET /api/model/info` | Tên, version, threshold, nguồn dữ liệu và số dòng train |
| `POST /api/predict` | Score, nhãn, trường thiếu và indicator đang bật |
| `POST /api/predict/batch` | Chấm 1–5.000 dòng trong một DataFrame, giữ thứ tự, hỗ trợ lấy indicator cho cặp hồ sơ |
| `GET /api/benchmark` | Đọc `test_at_opt` của 10 model và bảng so sánh feature từ kết quả nghiên cứu |

- [x] Trả version và threshold cho cả hai API dự đoán. So sánh score chưa làm tròn với threshold bằng `>=`. Tắt cache dự đoán và loại dữ liệu hồ sơ khỏi log.
- [x] Test CLI, single và batch trên cùng artifact. Test batch 0, 1, 2, 250, 5.000 và 5.001 dòng. Xác nhận các request liên tiếp không tải lại model.

**Nghiệm thu** — Chạy được ví dụ trên Swagger. CLI và hai API cho nhãn giống nhau, score khớp trong sai số cho phép.

## Phase 2 · React và Simulator một hồ sơ

- [x] Khởi tạo `frontend/` với React, TypeScript, Vite và lockfile. Cấu hình proxy `/api`, API client có kiểu dữ liệu và lệnh lint, test, build.
- [x] Tạo khung điều hướng cho `/`, `/simulator`, `/what-if`, `/batch`, `/insights`. Áp dụng typography, màu, spacing, focus và breakpoint trong DESIGN.
- [x] Giữ state trong bộ nhớ phía trên router. Chặn gửi trùng, bỏ response cũ khi sửa input, giữ nội dung khi retry và xóa dữ liệu phiên khi refresh.
- [x] Làm form 8 trường có đơn vị, validation, reset và 3 preset giả lập cho score khác nhau. Nạp sẵn một preset và phân biệt ô trống với số 0.
- [x] Gọi API thật. Hiện score, nhãn, threshold, trường thiếu và mô tả indicator. Gắn “Synthetic inputs only”, ẩn kết quả cũ khi sửa và chỉ bật **What-if scenario** cho kết quả còn hiệu lực.

**Nghiệm thu** — Từ `/simulator`, chạy một preset và đối chiếu với CLI. Thử thiếu trường, sửa khi đang tải và retry sau lỗi mạng.

- [x] Yêu cầu xác nhận giới hạn của demo khi mở app, kèm chuyển động logo. Đánh dấu trường bắt buộc bằng sao đỏ. Dùng xanh, vàng và đỏ cho điểm, với vùng vàng cách ngưỡng tối đa 5 điểm phần trăm.

## Phase 3 · Simulator hai hồ sơ và What-if

- [x] Trong Simulator, dùng nút cộng và trừ để thêm hoặc bỏ B mà vẫn giữ hồ sơ A. Cho phép chỉnh B độc lập, chấm cả hai trong một batch.
- [x] Hiển thị bảng số và giải thích khi hover, focus hoặc chạm. Bo viền mảnh quanh DTI và risk score thấp hơn, các dòng khác chọn giá trị cao hơn. Bỏ viền khi bằng nhau hoặc thiếu dữ liệu. Xóa highlight khi sửa.
- [x] Cho mở What-if từ A, B hoặc preset. Giữ bản gốc cố định, chỉnh trên bản sao và gửi cả hai trong cùng request để dùng cùng version.
- [x] Hiện trường và indicator thay đổi, hai nhãn và chênh lệch `100 × (scenario − original)` theo điểm phần trăm. Chỉ làm tròn chênh lệch đến hai chữ số thập phân sau khi tính. Hiện “Almost no change” khi độ lớn khác 0 và dưới 0,005 điểm phần trăm. Giải thích trường hợp input đổi nhưng score giữ nguyên. Reset về bản gốc.

**Nghiệm thu** — Hai bản giống nhau cho chênh lệch 0. Reset không sửa hồ sơ nguồn. Kiểm tra hòa, số dư âm, dữ liệu thiếu, màn hình nhỏ và chế độ giảm chuyển động.

## Phase 4 · Batch Prediction và CSV

- [x] Thêm chọn file, kéo thả, tải template và mở [250 dòng mẫu](examples/synthetic/predict.csv). Parse CSV tại trình duyệt. Kiểm tra 8 header, giới hạn dòng và dữ liệu từng ô. Báo cột thừa trước khi bỏ qua.
- [x] Preview 10 dòng đầu. Đếm tổng, hợp lệ, lỗi và giá trị thiếu theo trường. Chỉ rõ dòng và cột cần sửa. Chặn file rỗng, quá 5.000 dòng hoặc có lỗi.
- [x] Giữ ID dạng text ở trình duyệt, tạo số dòng khi thiếu ID. Chỉ gửi 8 trường model và ghép kết quả theo vị trí gốc.
- [x] Hiển thị số khoản vay, score trung bình, số dự đoán default, tổng tiền vay, histogram và phân bố nhãn trên toàn bộ batch.
- [x] Thêm tìm ID, lọc nhãn, sort score và phân trang. **Inspect** và **What-if** mở bản sao hồ sơ. Giữ bộ lọc và trang khi quay lại.
- [x] Export toàn bộ theo thứ tự nhập với ID, 8 input, score đầy đủ độ chính xác và nhãn. Test ID có số 0 đầu, ID trùng và các ô nullable.

**Nghiệm thu** — File mẫu xuất đủ 250 dòng sau khi lọc và sort. Tổng quan không đổi. Chọn một dòng và đối chiếu kết quả giữa Batch, Simulator và bản gốc trong What-if.

## Phase 5 · Model Insights và Landing Page

- [x] Tại `/insights`, tải riêng benchmark và metadata model đang chạy. Cho sort 10 model theo accuracy, F1, ROC-AUC và PR-AUC. Giải thích lựa chọn MLP, quá trình 8 input → 7 phép đo → 19 feature, cutoffs theo fold và threshold từ dự đoán ngoài fold.
- [x] Minh họa accuracy MLP từ 82,90% lên 88,30% trên holdout nghiên cứu 4.000 dòng. Phân biệt kết quả đánh giá trước khi refit với model phục vụ inference đã fit lại trên 20.000 dòng gốc. Nêu giới hạn calibration, fairness và kiểm chứng bên ngoài. Liên kết tới notebook.
- [x] Tại `/`, thêm tiêu đề, hồ sơ minh họa có nhãn, lưu ý chỉ dùng dữ liệu giả lập và không đưa ra quyết định tín dụng. Thêm ví dụ What-if, link Model Insights và GitHub.
- [x] Nối **Try Simulator** với preset và **Explore sample portfolio** với preview 250 dòng. Dùng lại luồng nạp dữ liệu từ Phase 2 và 4.

### Mở rộng Model Insights · Cùng route `/insights`

Giữ 5 trang MVP. Tham khảo bản nguồn báo cáo local `report/latex/loan_default_report.tex`, mục 2–5 và hình 13–15. Các mục đã đánh dấu ở trên thuộc bản ban đầu.

- [x] **Dữ liệu.** Viết script offline tạo JSON tổng hợp có version từ tập train 16.000 và holdout 4.000 trước refit. Lưu seed, cách chia nhóm và threshold. Đối chiếu báo cáo và metrics. Không dùng model refit 20.000 dòng để tính lại lỗi holdout.
- [x] **API.** Mở rộng `Benchmark` trong `api/schemas.py` và `GET /api/benchmark` với `exploration` và `evaluation` tùy chọn. Giữ response cũ khi thiếu dữ liệu bổ sung. Test không trả hồ sơ, ID hay score từng dòng.
- [x] **Giao diện.** Tách bốn panel từ `Insights` trong `frontend/src/main.tsx`. Dùng chung dữ liệu, giữ sort khi đổi tab, tách metadata model đang chạy. Thêm nguồn notebook, bảng thay thế biểu đồ và trạng thái thiếu dữ liệu.
- [x] **Data Exploration.** Mặc định mở tab này. Vẽ phân bố nhãn, default rate theo credit score và DTI, so sánh thiếu và có dữ liệu cho số dư và thâm niên. Kiểm tra baseline 38,66%, cỡ nhóm và khoảng Wilson 95%.
- [x] **EDA tương tác.** Hai biểu đồ chọn độc lập 12 biến số theo notebook 1 §7.1, mặc định Credit Score và DTI. Dùng vạch dọc mảnh khi hover. Biểu đồ missingness hiện mặc định đủ 7 biến, nhấn mạnh `account_balance` và `years_employed`, và bảng số liệu có thể mở rộng.
- [x] **Feature Engineering.** Minh họa 8 → 7 → 19, giải thích cutoffs theo fold. Vẽ 5 cặp accuracy từ `refit_comparison.csv`. Kiểm tra MLP tăng 5,40 điểm phần trăm, tương ứng 216 dự đoán đúng thêm. Thêm demo nhập hoặc kéo Credit Score để xem bin, flags và risk points ở ngưỡng nghiên cứu 580 và 650.
- [x] **Benchmark.** Đưa bảng 10 model hiện tại vào tab riêng, đồng bộ biểu đồ ranking và bảng theo metric và thứ tự sắp xếp, kiểm tra đủ 4 metric và giải thích lựa chọn MLP cùng đánh đổi về average precision.
- [x] **Evaluation.** Tạo ma trận nhầm lẫn tại 0,54, precision, recall, đường ROC và PR của MLP và Random Forest. Hiện số lỗi theo nhóm điểm và top 10 permutation importance từ 20 lần xáo trộn mỗi feature trên holdout. Đối chiếu bảng dưới với mục 5.3 của báo cáo.
- [x] **Kiểm thử.** Kiểm tra tổng các nhóm, metric khớp JSON, điều hướng bàn phím, màn hình 320px, retry và trường hợp thiếu diagnostics. Chạy lại test API, frontend và E2E sau khi mở rộng.

| Tổng điểm | Hồ sơ | Báo động nhầm (FP) | Bỏ sót default (FN) |
|---|---:|---:|---:|
| 0–5 | 2.110 | 16 | 222 |
| 6–7 | 1.247 | 90 | 59 |
| 8–14 | 643 | 79 | 2 |
| Tổng | 4.000 | 185 | 283 |

**Nghiệm thu** — Cả 4 tab hoạt động trong một trang, giữ nguyên 5 mục trang của MVP. Ma trận có TN 2.268, FP 185, FN 283, TP 1.264. Hai CTA trang chủ vẫn mở đúng dữ liệu trên desktop và mobile.

## Phase 6 · Docker và triển khai trên Render

**Mục tiêu** — Một Render Web Service phục vụ cả 5 trang React và FastAPI trên cùng URL HTTPS. Dùng model gốc đã refit, chỉ nhận hồ sơ giả lập. Không train lại trên Render.

### 6.1 · Đóng gói và chạy thử

- [ ] Tạo `Dockerfile` nhiều giai đoạn. Build React bằng `npm ci` và `npm run build` trong `frontend/`. Dùng Python 3.14 và `uv sync --frozen --no-dev` cho runtime. Kiểm tra thư viện hệ thống cần cho LightGBM.
- [ ] Chỉ copy mã cần chạy, `frontend/dist`, dữ liệu mẫu cần thiết và kết quả nghiên cứu tổng hợp. Tắt route `/mockup` trong production. Tạo `.dockerignore` loại `data/`, `models/`, `*.joblib`, `*.b64`, `.env*`, report, notebook, Git và môi trường local. [Render có thể đưa Secret Files vào thư mục build](https://render.com/docs/docker), tránh dùng `COPY . .`.
- [ ] Chạy Uvicorn bằng user không có quyền root. Dùng entrypoint mở rộng biến môi trường với `exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}" --no-access-log` trong môi trường Python đã cài dependencies.
- [ ] Cho phép cấu hình đường dẫn model lúc khởi động, giữ mặc định local. Build bằng `docker build -t creditlens .`, chạy với model mount chỉ đọc. Kiểm tra image không chứa model, dữ liệu gốc hoặc secrets.

### 6.2 · Cấu hình Render và CI

- [ ] Xác minh quyền triển khai model và công bố số liệu tổng hợp trước khi mở demo. Tạo [Web Service](https://render.com/docs/web-services) từ repo GitHub, chọn Docker, thư mục gốc repo và health check `/api/health`.
- [ ] Lưu bản Base64 của artifact tin cậy dưới dạng [Secret File](https://render.com/docs/configure-environment-variables) `mlp_pipeline.joblib.b64`. Khi container chạy, đọc từ `/etc/secrets/`, giải mã vào file tạm riêng và kiểm tra SHA-256 với digest cấu hình riêng trước khi load Joblib. Giữ kiểm tra nguồn model hiện có. Nếu thiếu file hoặc sai hash, dừng khởi động. Không in nội dung secret ra log.
- [ ] Thêm GitHub Actions cho PR và push. Chạy test Python với fixture, lint, test và build frontend, sau đó build Docker image không cần model riêng tư. Khi CI chạy ổn định, bật [After CI Checks Pass](https://render.com/docs/deploys) trên nhánh triển khai.

### 6.3 · Nghiệm thu bản public

- [ ] Kiểm tra HTTPS, mở trực tiếp và refresh cả 5 route. Đối chiếu `/api/model/info` với version và threshold local. Xác nhận health chỉ trả thành công khi model sẵn sàng.
- [ ] Thử hai hành trình từ Landing Page trên desktop và mobile. So sánh một dự đoán với CLI, export đủ 250 dòng, kiểm tra 4 tab Model Insights và xác nhận log không chứa hồ sơ.
- [ ] Đo cold start, độ trễ và bộ nhớ với batch 5.000 dòng trên Render. Kiểm tra sau restart, ghi lại cách khôi phục bản deploy và model tương thích nếu có lỗi.

**Nghiệm thu** — Từ cửa sổ ẩn danh, người xem mở được URL công khai và hoàn thành cả hai luồng mẫu. Kết quả khớp local sau restart. Ghi URL và phiên bản đã kiểm tra vào README.

## Kiểm chứng trên máy local · 14/12/2026

- Model Insights đã qua 14 test Python, 4 test frontend, 14 test E2E toàn ứng dụng, lint và build. Bốn tab dùng chung một lần tải benchmark. Đã kiểm tra bàn phím, retry và thiếu dữ liệu ở 320px và desktop.
- Dùng `uv run python -m scripts.build_feature_evidence` để tái tạo `frontend/src/featureEvidence.json` từ CSV gốc. Build lại frontend để cập nhật demo cutoffs và permutation importance.
- Dùng `uv run python -m scripts.build_insights` để tái tạo [JSON tổng hợp](results/insights.json). Random Forest dùng 350 cây theo notebook 3c để khớp 7 metric đã lưu. Cấu hình 500 cây trong báo cáo cho ROC-AUC khác. Xem [ghi chú tái lập](docs/architecture.md#model-insights-aggregates).

- `uv run python -m unittest discover -s tests -v` kiểm tra pipeline, hợp đồng API và nguồn artifact. Test tích hợp model gốc cần file riêng tư trong `models/`. Bộ test còn lại dùng fixture tạm.
- `npm run lint --prefix frontend`, `npm test --prefix frontend` và `npm run build --prefix frontend` kiểm tra TypeScript, CSV và tính chênh lệch.
- `npm run e2e --prefix frontend` chạy trên Chrome khi app đang mở tại cổng 8000. Kiểm tra màn hình 1360px và 320px, lỗi mạng, đổi input khi đang gửi, export và batch tối đa.
- Bản refit hiện tại dùng ngưỡng 0,54. Đối chiếu CLI và API trên input mẫu cho nhãn giống nhau và sai số score tối đa cho phép 10⁻¹².
- Đo 6 request liên tiếp bằng FastAPI TestClient, mỗi request 5.000 dòng mẫu. Trung vị 30,95 ms. Đỉnh RSS của tiến trình Python tăng từ 178,2 lên 191,2 MiB. Phép đo local gồm test client và server cùng tiến trình, chưa đo tải đồng thời hay độ trễ mạng.
