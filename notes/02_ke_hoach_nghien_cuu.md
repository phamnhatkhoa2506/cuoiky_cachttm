# Kế hoạch nghiên cứu — LeJEPA final project

> Trạng thái: **ĐÃ DUYỆT 2026-11-30** (H1–H4 ✔, NeurIPS template ✔, ~40 GPU-h ✔, ViT-Tiny nếu còn thời gian) · Ngày lập: 2026-11-30 · Người thực hiện: 1 người · Hạn: ~2026-12-12 → 12-14
> Ngôn ngữ paper: tiếng Anh, LaTeX, ~10 trang (chưa kể references + appendix).
> Tài nguyên: laptop CPU (Ryzen 5 3500U, 14 GB) + Kaggle (T4×2 / P100, ~30 GPU-h/tuần) + Colab (T4, dự phòng).
> Ghi chú nền: `notes/01_doc_hieu_lejepa.md`.

---

## 0. Câu hỏi nghiên cứu & tiêu đề

**Tiêu đề dự kiến:** *Isotropic, Gaussian, or Both? Dissecting the Embedding Prior of LeJEPA*

**Câu hỏi trung tâm.** LeJEPA khẳng định embedding nên là **Gaussian đẳng hướng** N(0, I). Mệnh đề này thực ra gồm 2 phần
tách rời được:
- (a) **đẳng hướng** — chỉ liên quan moment bậc 2 (Cov = I);
- (b) **Gaussian** — ràng buộc mọi moment bậc cao.

Ta hỏi: *mỗi phần có ích cho loại probe nào, trong điều kiện nào, và việc ép (b) bằng SIGReg trên minibatch có cái giá ẩn nào không?*

**Đóng góp dự kiến (để viết vào Intro):**
1. Phân tích lý thuyết: với linear probe, lợi ích của đẳng hướng **chỉ** đi qua regularization và tương đương một
   *giả định về prior của tác vụ* (Prop. 1–2). Phần Gaussian chỉ được biện minh bởi probe cục bộ (kNN/kernel).
2. Chỉ ra bias minibatch của SIGReg làm co embedding với hệ số **1 − 1/N** (Prop. 3), và đưa ra bộ ước lượng
   U-statistic **không chệch, vẫn O(N)** (Prop. 4).
3. Kiểm chứng thực nghiệm có kiểm soát trên CIFAR-10/100 (ResNet-18): SIGReg-EP vs biến thể chỉ khớp 2 moment,
   biến đổi phổ hậu kỳ, và ablation kích thước mẫu của SIGReg.

---

## 1. Giả thuyết, dự đoán kiểm chứng được, tiêu chí kết luận

Nguyên tắc: **viết trước tiêu chí ủng hộ/bác bỏ** (pre-registration nhẹ) rồi mới chạy. Kết quả âm tính vẫn được
báo cáo nguyên trạng — vẫn là kết quả khoa học.

### H1 — Đẳng hướng chỉ có ích cho linear probe thông qua regularization (≡ một giả định về prior)

**Lý thuyết (sẽ viết thành mệnh đề + chứng minh ở appendix):**
- *Prop. 1 (bất biến):* nếu Z' = Z·A với A khả nghịch thì OLS/logistic **không regularization** cho dự đoán trùng
  khít ⇒ phương sai dự đoán không phụ thuộc Σ (Lemma 2 của paper chỉ nói về phương sai *tham số*).
- *Prop. 2 (ridge = prior):* ridge với hệ số λ trên đặc trưng Z là ước lượng MAP với prior β ~ N(0, σ²/λ · I)
  *trong tọa độ của Z*. Nếu prior thật của tác vụ là đẳng hướng trong tọa độ Z_iso thì Z_iso + ridge là Bayes-optimal và mọi
  Z_aniso = Z_iso·A đều tệ hơn (prior lệch). Ngược lại, nếu tín hiệu nhãn tập trung ở các hướng phương sai lớn thì
  giữ một phần bất đẳng hướng lại **có lợi**. ⇒ Lemma 1 của paper chỉ là phát biểu minimax.

**Dự đoán:**
- P1.1: khoảng cách accuracy giữa đặc trưng đã làm trắng (whitened) và đặc trưng gốc → 0 khi regularization → 0
  hoặc khi số mẫu huấn luyện probe lớn.
- P1.2: ở chế độ few-shot (1–10 mẫu/lớp), khi regularization được tune, accuracy theo tham số phổ γ
  (γ=0: làm trắng, γ=1: gốc, γ=2: phóng đại bất đẳng hướng) có cực đại tại γ\* phụ thuộc **độ thẳng hàng giữa
  nhãn và các PC lớn** (đo bằng tỉ lệ phương sai giữa các lớp nằm trong top-k PC).

**Tiêu chí:** ủng hộ nếu (i) |Δacc(γ=0 vs γ=1)| < 0.5 điểm khi đã tune regularization và N_probe đầy đủ, và
(ii) ở few-shot, dấu của Δacc khớp với dấu dự đoán từ độ thẳng hàng trên ≥ 2/3 bộ đặc trưng.

### H2 — Phần "Gaussian" (moment bậc cao) có ích cho kNN, gần như không có ích cho linear probe

So sánh hai regularizer **chỉ khác nhau ở test 1D**, giữ nguyên mọi thứ khác (cùng hướng chiếu, cùng λ-sweep):
- **EP**: SIGReg gốc (Epps–Pulley).
- **2M**: test 2 moment T = mean² + (std − 1)² trên từng hướng chiếu (paper, Sec 5.2 / B.14: tương đương ép E[Z]=0, Cov=I,
  "tái tạo VICReg"; paper khuyến cáo không dùng nhưng **không có thí nghiệm**).
- (tùy chọn nếu dư compute) **EJB**: Extended Jarque–Bera (4 moment) — kiểm tra khẳng định "moment bậc cao không ổn định" (Thm 3–4).

**Dự đoán:**
- P2.1: embedding 2M đẳng hướng gần như EP (phổ hiệp phương sai giống nhau) nhưng **không Gaussian**
  (EP-statistic và excess kurtosis trên 10k hướng ngẫu nhiên cao hơn rõ).
- P2.2: linear probe: |acc_EP − acc_2M| < 1 điểm.
- P2.3: kNN (k=20, Euclid và cosine): acc_EP − acc_2M > 1 điểm.

**Thí nghiệm phụ H2b (CPU, hậu kỳ, nhân quả hơn):** lấy đặc trưng đã học, giữ nguyên hiệp phương sai nhưng thay đổi độ
Gaussian: (i) làm "kém Gaussian" — làm trắng → biến đổi phi tuyến theo từng tọa độ của một phép quay ngẫu nhiên
(ví dụ sign(x)|x|^p) → làm trắng lại; (ii) làm "Gaussian hơn" — Gaussian hóa lặp (RBIG: quay ngẫu nhiên + Gaussian hóa
biên theo hạng). Đo linear vs kNN. Dự đoán: linear gần như không đổi, kNN thay đổi theo độ Gaussian.

**Tiêu chí:** ủng hộ nếu P2.2 và P2.3 cùng đúng (trung bình 3 seed, khoảng tin cậy 95% của hiệu không chứa 0 với P2.3).
Nếu kNN cũng không khác ⇒ kết luận: ở quy mô này Gaussian hóa vượt quá đẳng hướng không mang lại lợi ích đo được
(vẫn là kết quả đáng báo cáo, phản biện trực tiếp Sec 3.2 của paper).

### H3 — Bias minibatch của SIGReg làm co embedding; U-statistic khử được với chi phí O(N)

**Lý thuyết:**
- *Prop. 3:* với trọng số w(t)=e^{-t²/2} như Alg. 1 và họ N(0, s²), điểm cực tiểu của kỳ vọng loss minibatch (V-statistic)
  là **s\*(N) = 1 − 1/N + O(1/N²)**. (Đã suy ra: L''(1) = (2/3)√(2π/3), B'(1) = (2/3N)√(2π/3) ⇒ s\*−1 = −1/N; kiểm tra số
  bằng tích phân: N=8 → 0.874, 16 → 0.937, 32 → 0.969, 128 → 0.992.)
- *Prop. 4:* |φ̂|²_U = (N·|φ̂|² − 1)/(N − 1) là ước lượng không chệch của |φ|² ⇒ SIGReg-U không chệch, vẫn O(N), sửa
  **1 dòng code**. (Paper chỉ nhắc U-statistic như một khả năng, không thử.)
  Kiểm tra Monte Carlo (20k minibatch, đúng quadrature 17 điểm của Alg. 1, `scratch/check_h3.py`): độ chệch của V tại
  s=1 là +0.132 / +0.066 / +0.016 với N = 8 / 16 / 64 (∝ 1/N đúng như Thm 6); của U là |·| < 4e-4 (≈ nhiễu MC).
  Ước lượng argmin bằng MC quá nhiễu khi N ≥ 16 (hàm mục tiêu rất phẳng) ⇒ trong paper dùng tích phân số / giải tích, không dùng MC.

**Thiết kế tách biến (điểm mạnh của thí nghiệm):** giữ batch tối ưu hóa = 256 cố định, nhưng tính SIGReg trên các
**chunk con kích thước n** rồi lấy trung bình ⇒ chỉ thay đổi kích thước mẫu của bộ ước lượng, không đổi số bước
tối ưu, nhiễu gradient của prediction loss hay chi phí tính toán.

**Dự đoán:**
- P3.1 (tổng hợp): tối ưu trực tiếp embedding tự do, std cuối ≈ 1 − 1/n với V, ≈ 1 với U.
- P3.2 (huấn luyện thật): std của embedding projector với V giảm khi n nhỏ (n ∈ {8, 16, 32, 64, 256}); với U thì
  phẳng hơn rõ.
- P3.3 (câu hỏi mở, không định hướng trước): sự co này có làm giảm linear/kNN accuracy ở n nhỏ không?

**Tiêu chí:** ủng hộ P3.1–P3.2 nếu độ dốc std theo 1/n của V lớn hơn đáng kể so với U (CI không chồng lấn).
P3.3 báo cáo như kết quả đo được.

### H4 (cơ hội, không tốn thêm GPU) — tương quan loss–accuracy bị gây nhiễu bởi λ và số epoch

Dùng lại log của tất cả các run (loss + accuracy theo checkpoint). So sánh Spearman: gộp tất cả (như paper) vs trong
cùng λ / cùng epoch. Dự đoán: tương quan trong nhóm thấp hơn rõ. Chỉ đưa vào paper nếu đủ số điểm (≥ 20 run).

---

## 2. Thiết lập thực nghiệm chung

### 2.1 Mã nguồn (tự cài đặt, gọn, kiểm tra được)
Tự viết lại LeJEPA tối giản theo Alg. 1–2 (~400 dòng) thay vì dùng repo chính thức, để kiểm soát được các biến thể
(EP / 2M / EJB, V / U, chunk-n). SIGReg-EP sẽ được **so khớp số học** với bản chính thức (sai lệch < 1e-5 trên cùng input).

```
demo_lejepa/
  paper/                 pdf + text của paper gốc
  notes/                 ghi chú, kế hoạch, nhật ký thí nghiệm
  src/lejepa_mini/
    sigreg.py            EP (V và U), 2M, EJB; chunked; chiếu ngẫu nhiên theo seed=step
    model.py             ResNet-18 kiểu CIFAR (conv3x3, bỏ maxpool) + projector MLP
    augment.py           augmentation chạy trên GPU (tránh nghẽn CPU trên Kaggle)
    train.py             vòng lặp huấn luyện, AMP, log JSON, lưu checkpoint + đặc trưng
    evaluate.py          linear probe, kNN, (kernel NW), few-shot
    diagnostics.py       phổ hiệp phương sai, effective rank, EP/kurtosis theo hướng, std
  tests/                 unit test CPU: SIGReg khớp bản chính thức, U không chệch, bất biến OLS
  experiments/
    configs/*.yaml       mỗi run một config
    h1_synthetic.py  h1_posthoc.py  h2b_posthoc.py  h3_synthetic.py  h4_analysis.py
  kaggle/                notebook mỏng: nạp src (Kaggle Dataset), chạy config, xuất results
  results/runs/<run_id>/ metrics.json, log.jsonl, features_{train,test}.npz (backbone + projector)
  figures/               PDF hình cho paper (sinh bằng script, có thể chạy lại)
  report/                LaTeX
```

### 2.2 Cấu hình huấn luyện mặc định (bám theo paper, thu nhỏ cho CIFAR)
| Mục | Giá trị | Ghi chú |
|---|---|---|
| Dữ liệu | CIFAR-10 (chính), CIFAR-100 (lặp lại cho H2) | tách 5k ảnh train làm **validation** để chọn λ |
| Backbone | ResNet-18 (CIFAR stem), đặc trưng 512-d | paper: với ResNet dùng toàn global view |
| Projector | MLP 512→2048→2048→128, BN+ReLU | paper Table 1d: dim nhỏ tốt hơn |
| View | V = 4 view 32×32 (augmentation kiểu SimCLR) | paper Table 7: 4 view ổn định |
| Loss | (1−λ)·pred + λ·SIGReg, λ mặc định 0.05 | pred: mọi view dự đoán trung bình các view |
| SIGReg | M = 512 hướng, resample mỗi step; t ∈ [−5, 5], 17 điểm | theo Alg. 1 |
| Tối ưu | AdamW, lr 5e-4 (sweep {5e-4, 2e-3} ở pilot), wd 5e-2, warmup 10 ep + cosine, batch 256, AMP | |
| Epoch | 100 (run chính), 50 (sweep/ablation) | chốt sau pilot đo thời gian |
| Đánh giá | linear probe (logistic, đặc trưng đã chuẩn hóa *và* thô), kNN k=20 (Euclid/cosine), trên backbone và projector | báo cáo cả hai biểu diễn (khoảng trống G5) |
| Seed | 3 seed cho các so sánh chính | mean ± std, CI 95% |

Mục tiêu sanity: linear probe ResNet-18 / CIFAR-10 / 100 epoch ≥ ~80% (mức điển hình của SSL ở quy mô này). Mục tiêu
**không phải** tái tạo số của paper (paper không có thiết lập này) mà là so sánh nội bộ có kiểm soát.

### 2.3 Ma trận run GPU và ngân sách

| Nhóm | Run | Epoch | Số run | GPU-h ước tính* |
|---|---|---|---|---|
| Pilot | đo thời gian, kiểm tra collapse khi λ=0, sweep lr | 10–50 | 3 | 2 |
| H2-sweep | {EP, 2M} × λ ∈ {0.02, 0.05, 0.1, 0.2}, 1 seed, chọn λ theo val | 50 | 8 | 8 |
| H2-main | {EP, 2M} × 3 seed tại λ tốt nhất, CIFAR-10 | 100 | 6 | 12 |
| H2-rep | {EP, 2M} × 1 seed, CIFAR-100 | 100 | 2 | 4 |
| H2-opt | EJB (nếu còn ngân sách) | 50 | 1–2 | 2 |
| H3 | {V, U} × n ∈ {8, 16, 32, 64, 256}, 1 seed; + 2 seed nữa cho n=16 | 50 | 14 | 14 |
| **Tổng** | | | **~34** | **~42** |

\*Giả định ~1 GPU-h / 50 epoch trên T4 — **sẽ đo lại ở pilot** và điều chỉnh. Kaggle T4×2 cho phép chạy 2 run song song
(mỗi GPU một run) ⇒ ~21 giờ thực. 2 tuần Kaggle (~60 GPU-h) + Colab dự phòng là đủ, có dư ~30%.
Phương án cắt giảm nếu chậm hơn dự kiến: 100 → 60 epoch; bỏ H2-opt; H3 chỉ giữ n ∈ {8, 32, 256}.

### 2.4 Thí nghiệm trên CPU (laptop)
- **H1-synthetic:** Z ~ N(0, Σ), K=64, phổ λ_k ∝ k^{−γ} (cùng tr Σ); task với β theo prior đẳng hướng / thẳng hàng PC lớn /
  thẳng hàng PC nhỏ; ridge λ ∈ [1e-4, 1e3]; logistic + L2; đo risk ratio aniso/iso. Kiểm chứng Prop. 1–2.
- **H1-posthoc:** đặc trưng từ (a) LeJEPA của mình, (b) ResNet-18 supervised (torchvision), (c) mạng khởi tạo ngẫu nhiên.
  Biến đổi phổ Z → U·diag(λ^{(γ−1)/2})·Uᵀ·Z với γ ∈ {0, 0.25, 0.5, 1, 1.5, 2}; few-shot {1, 5, 10, 100, all}/lớp × 10 lần lấy mẫu;
  tune C bằng cross-validation lồng nhau.
- **H2b-posthoc:** như đã mô tả ở H2.
- **H3-synthetic:** tái tạo thiết lập Fig. 6 của paper (embedding tự do, D=128) nhưng lấy minibatch n từ một pool lớn;
  V vs U; đo std và EP so với N(0,1) trên mẫu lớn.

### 2.5 Thống kê & tính tái lập
- 3 seed cho so sánh chính; báo cáo mean ± std; hiệu ghép cặp theo seed + CI 95% (bootstrap trên tập test × seed).
- Few-shot: 10 lần lấy mẫu tập huấn luyện probe; báo cáo CI.
- Mọi hình/bảng sinh từ `results/` bằng script; config + seed + git-hash (hoặc hash mã nguồn) lưu cùng mỗi run.
- `notes/03_nhat_ky_thi_nghiem.md`: ghi mỗi ngày đã chạy gì, vấn đề gì, quyết định gì.

---

## 3. Lịch trình (14 ngày, bắt đầu khi được duyệt)

| Ngày | Việc | Sản phẩm / điểm kiểm tra |
|---|---|---|
| 1 | Viết `src/` + unit test CPU (SIGReg khớp bản chính thức, U không chệch, Prop. 1) | test pass |
| 2 | Pilot trên Kaggle (thời gian/epoch, λ=0 collapse, lr); song song CPU: H3-synthetic, H1-synthetic | **chốt số epoch + ngân sách** |
| 3–4 | H2-sweep (GPU); CPU: viết chứng minh Prop. 1–4 (appendix) | chọn λ cho EP/2M |
| 5–7 | H2-main + H3 (GPU, 2 run song song); CPU: H1-posthoc với đặc trưng từ pilot/sweep | đủ run cho H2, H3 |
| 8 | H2-rep CIFAR-100, (EJB); CPU: H2b-posthoc, H4 | toàn bộ số liệu |
| 9–10 | Phân tích, hình, bảng, kiểm định thống kê; quyết định ủng hộ/bác bỏ theo tiêu chí §1 | `figures/`, bảng kết quả |
| 11–13 | Viết paper (LaTeX), mình viết nháp → bạn đọc/sửa | bản nháp đầy đủ |
| 14 | Dự phòng / chỉnh sửa / kiểm tra lại số liệu | bản nộp |

Điểm dừng để bạn duyệt giữa chừng: **cuối ngày 2** (sau pilot: số epoch, ngân sách, sanity accuracy) và **cuối ngày 10**
(kết quả trước khi viết).

---

## 4. Dàn ý paper (~10 trang, tiếng Anh)

| § | Nội dung | Trang |
|---|---|---|
| Abstract | | – |
| 1 Introduction | Bối cảnh JEPA/LeJEPA; câu hỏi "isotropic vs Gaussian"; 3 đóng góp | 1 |
| 2 Background | JEPA, collapse, LeJEPA loss, SIGReg/Epps–Pulley (ký hiệu thống nhất) | 1 |
| 3 Theory | 3.1 Linear probes: invariance & ridge-as-prior (Prop. 1–2); 3.2 Where Gaussianity enters: local probes & Fisher information (đọc lại Thm 7–8, chỉ ra chỗ chỉ là cận trên); 3.3 Minibatch bias of SIGReg & U-statistic fix (Prop. 3–4) | 2.5 |
| 4 Experimental setup | Dữ liệu, mô hình, biến thể EP/2M/U, giao thức đánh giá, thống kê | 1 |
| 5 Results | 5.1 H1 (synthetic + post-hoc spectrum); 5.2 H2 (EP vs 2M + H2b); 5.3 H3 (shrinkage, V vs U); 5.4 H4 (nếu có) | 3 |
| 6 Discussion & Limitations | Quy mô nhỏ (CIFAR, ResNet-18), số seed, khả năng tổng quát lên ViT/ImageNet | 0.5 |
| 7 Conclusion | | 0.25 |
| References | | ngoài 10 trang |
| Appendix | Chứng minh, hình bổ sung, chi tiết siêu tham số, lỗi nhỏ phát hiện trong paper gốc (G6) | ngoài 10 trang |

Template: mặc định **NeurIPS 2025 style** (`neurips_2025.sty`, chế độ preprint) — đổi được nếu môn học có template riêng.
Hình dự kiến (~6): (1) sơ đồ tách "isotropic vs Gaussian"; (2) H1 risk ratio theo ridge & κ; (3) H1 few-shot acc theo γ;
(4) H2 linear vs kNN + Gaussianity diagnostics; (5) H3 std theo n (V vs U) lý thuyết + thực nghiệm; (6) H4 scatter.

---

## 5. Rủi ro & phương án

| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| Kaggle nghẽn ở augmentation CPU | GPU util < 50% ở pilot | augmentation trên GPU (đã dự kiến), giảm V xuống 2 |
| Chậm hơn ước tính | > 1.5 GPU-h / 50 ep | giảm epoch, bỏ H2-opt, rút gọn lưới n của H3 |
| Biến thể 2M collapse / không ổn định | loss NaN, rank thấp | tune λ rộng hơn; nếu vẫn hỏng → đây là bằng chứng ủng hộ paper, báo cáo như kết quả |
| H2 không có khác biệt kNN | CI chứa 0 | báo cáo kết quả âm tính, bổ sung H2b hậu kỳ để có kết luận nhân quả |
| H3 co embedding nhưng không ảnh hưởng accuracy | | vẫn có đóng góp: lý thuyết + sửa O(N) + đo đạc; bàn về khi nào bias quan trọng (batch nhỏ / DDP per-GPU) |
| Hết quota Kaggle | | Colab T4; chạy song song 2 GPU trên Kaggle T4×2 |
| Thiếu thời gian viết | ngày 10 chưa xong số liệu | cắt H4, CIFAR-100; giữ H1–H3 cốt lõi |

---

## 6. Điểm cần bạn quyết định khi duyệt
1. Đồng ý luận điểm trung tâm + H1–H3 (H4 tùy chọn)?
2. Template: NeurIPS 2025 hay template riêng của môn học?
3. Ngân sách: chấp nhận ~40 GPU-h trên Kaggle/Colab?
4. Có muốn thêm thiết lập ViT nhỏ (ViT-Tiny) cho H2 để tăng tính tổng quát không? (+~10 GPU-h)
