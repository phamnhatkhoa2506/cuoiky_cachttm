# Ghi chú đọc hiểu: LeJEPA (Balestriero & LeCun, arXiv 2511.08544v3)

Nguồn: `paper/lejepa_2511.08544.pdf` (50 trang, phần chính 18 trang). Text: `paper/lejepa.txt`.

## 1. Paper nói gì (tóm tắt 1 đoạn)

JEPA học bằng cách bắt embedding của các view (augmentations) khác nhau của cùng một ảnh phải dự đoán được nhau.
Nếu chỉ có vậy thì mô hình sẽ collapse (mọi ảnh cho ra cùng một vector). Các phương pháp hiện nay chống collapse
bằng heuristics (stop-grad, EMA teacher, predictor, whitening...). LeJEPA: (i) chứng minh embedding **nên** có
phân phối **Gaussian đẳng hướng** N(0, I) để tối thiểu rủi ro trên tác vụ downstream "bất kỳ"; (ii) đề xuất
**SIGReg** để ép phân phối đó một cách rẻ: chiếu embedding lên M hướng ngẫu nhiên, trên mỗi hướng làm kiểm định
1 chiều Epps–Pulley (so sánh hàm đặc trưng thực nghiệm với e^{-t²/2}); (iii) loss = (1-λ)·prediction + λ·SIGReg,
chỉ có một siêu tham số λ (mặc định 0.05).

## 2. Cấu trúc lập luận (cần nắm chắc để viết phần lý thuyết)

| Bước | Phát biểu | Vị trí | Giả thiết then chốt |
|---|---|---|---|
| Probe tuyến tính, bias | Lemma 1: nếu Σ không đẳng hướng thì **tồn tại** task y mà ridge (λ>0) có bias lớn hơn | Sec 3.1, B.1 | cùng tổng phương sai tr(Σ); β_true chọn theo trị riêng nhỏ nhất |
| Probe tuyến tính, phương sai | Lemma 2: OLS (λ=0), tr Var(β̂) nhỏ nhất khi đẳng hướng (Jensen trên 1/λ_k) | Sec 3.1, B.2 | so sánh phương sai **tham số**, không phải phương sai **dự đoán** |
| Probe phi tuyến | Thm 1/7/8: integrated squared bias của kNN (bán kính r0) và Nadaraya–Watson ∝ Fisher information J(p); với tr(Σ) cố định, J(p) ≥ tr(Σ⁻¹) (Cramér–Rao), bằng nhau ⇔ Gaussian; tr(Σ⁻¹) nhỏ nhất ⇔ Σ = sI | Sec 3.2, A, B.3–B.7 | prior đẳng hướng trên gradient của task: E[∇η∇ηᵀ]=τ²I; chỉ xét **bias**, bỏ qua variance (kNN) |
| Cramér–Wold | P = Q ⇔ mọi phép chiếu 1D trùng nhau | Lemma 3, Thm 2 | cần **mọi** hướng (mesh → 0) |
| Chọn test 1D | moment: không định danh với hữu hạn moment (Thm 3) + gradient bùng nổ; CDF: cần sort, không khả vi; **Epps–Pulley (CF)**: gradient bị chặn 4/(N s²) (Thm 4), O(N), all_reduce được | Sec 4.2 | |
| Số hướng M | Thm 5: sai số ≤ C(K,α)·M^{-2α/(K-1)} nhờ độ trơn Sobolev α; thêm "SGD resample mỗi bước" | Sec 4.3 | α lớn (không kiểm chứng được) |
| Bias minibatch | Thm 6: E[L̂_N] = L + (1/N)∫w(t)(1-\|φ_P(t)\|²)dt | Sec 5.1, B.13 | tác giả nói "không đáng kể kể cả N=16", **không có thí nghiệm** |
| Quan hệ VICReg | dùng T = mean² + (std-1)² trong SIGReg ⇒ ép E[Z]=0, Cov=I ⇒ "tái tạo VICReg"; tác giả khuyên không dùng vì shortcut (Thm 3) | Sec 5.2, B.14 | **không có thí nghiệm so sánh** |

Cài đặt (Alg. 1, 2): t ∈ linspace(-5,5,17), trọng số e^{-t²/2}, trapezoid, nhân N; A ~ randn rồi chuẩn hóa cột,
seed = global_step (resample mỗi bước). Prediction loss: mọi view dự đoán **trung bình các global view** (Eq. 5–7).
SIGReg tính **riêng từng view** trên batch rồi lấy trung bình. Mặc định: λ=0.05, V_g=2, V_l=6 (V=8), M=1024,
batch ≥128, AdamW, không predictor, không EMA teacher.

## 3. Kết quả thực nghiệm chính

- ImageNet-1k ViT-H/14: 79% linear probe; ViT-L 77.1%, ConvNeXtV2-H 78.5%.
- Ổn định theo λ, số view, batch (Fig 8, Table 1, Table 7). Batch 128 vẫn được 72.2% (ViT-L, IN1k, 100 ep).
- ~50 kiến trúc timm < 20M params trên ImageNet-10: 91.5–95% (Fig 9).
- Training loss tương quan Spearman ~85% với accuracy; chia cho λ^0.4 → ~99% (Fig 10, 11, Eq. 8).
- In-domain (Galaxy10, 11k ảnh): LeJEPA ResNet-34 78.17% (frozen) > DINOv3 ViT-S 71.38% (Table 3).
- Bỏ predictor / EMA không collapse (Table 4).

## 4. Điểm yếu / khoảng trống đã phát hiện (nguồn giả thuyết)

**G1 — Lemma 2 không nói về rủi ro dự đoán.** Z_iso, Z_aniso được giả định *cùng column span* ⇒ Z_aniso = Z_iso·A.
Với OLS (λ=0), giá trị dự đoán **trùng khít** (bất biến với phép biến đổi tuyến tính khả nghịch); phương sai dự đoán
in-distribution ≈ σ²K/N bất kể Σ. Kiểm tra số (`scratch/sanity.py`): max|pred_iso − pred_aniso| = 5.5e-14 khi ridge=0,
nhưng 0.37 / 1.67 / 3.75 khi ridge = 1 / 10 / 100. ⇒ Với probe tuyến tính, đẳng hướng **chỉ có tác dụng qua
regularization** (weight decay, early stopping của SGD). Lemma 1 cũng chỉ là "tồn tại task xấu" (minimax),
ngược lại cũng tồn tại task mà anisotropic tốt hơn (β thẳng hàng với trị riêng lớn).

**G2 — Phần "Gaussian" (khác "đẳng hướng") chỉ được biện minh bởi probe phi tuyến.** Lemma 1–2 chỉ cần moment bậc 2.
Tính Gaussian đến từ Thm 7/8 (kNN/kernel), và Thm 8 thực chất chỉ tối thiểu một **cận trên** (dùng (a+b)²≤2a²+2b² và
Cauchy–Schwarz), không phải bản thân ISB. ⇒ Nếu đúng như lý thuyết thì một biến thể chỉ khớp 2 moment (kiểu VICReg)
phải **ngang** SIGReg ở linear probe và **thua** ở kNN. Paper khuyến cáo chống biến thể này nhưng không có thí nghiệm.

**G3 — Bias minibatch của SIGReg thưởng cho co cụm.** Số hạng (1−|φ_P|²)/N nhỏ nhất khi |φ_P|=1 (phân phối suy biến),
nên kỳ vọng loss minibatch có cực tiểu **không** ở N(0,1). Tính số với đúng trọng số của Alg. 1, cực tiểu trong họ
N(0,s²) là s* ≈ 1 − 1/N: N=8 → 0.874, 16 → 0.937, 32 → 0.969, 128 → 0.992. Thêm vào đó prediction loss cũng
kéo về co cụm. Cách sửa rẻ: U-statistic (bỏ các số hạng j=l) — paper nhắc tới nhưng không thử.

**G4 — Tương quan loss–accuracy có thể bị gây nhiễu.** Spearman gộp qua nhiều λ, lr, wd, số epoch; α=0.4 chọn hậu
nghiệm trên chính dữ liệu đó (lạc quan). Chưa kiểm tra tương quan *trong* cùng λ / cùng epoch.

**G5 — Lý thuyết nói về embedding được đánh giá, nhưng SIGReg áp lên đầu ra projector**, còn probe dùng backbone.
Table 1d: projector dim nhỏ (64) lại tốt nhất. Chưa đo backbone có Gaussian/đẳng hướng hay không.

**G6 — Lỗi nhỏ (có thể nêu trong phần related/critique):** chú thích Fig 17 đảo ngược (nói anisotropic có phương sai
thấp hơn); Fig 18 tham chiếu "thm. 6" thay vì Lemma 1; Thm 2 ghi "test cho Eq. (3)" nhưng ý là Eq. (2); text nói
w(t)=e^{-t²/σ²}, σ=1 nhưng code dùng e^{-t²/2} (σ=√2).

## 5. Giả thuyết đề xuất (bản nháp)

Luận điểm trung tâm: *tách "tiên nghiệm Gaussian đẳng hướng" của LeJEPA thành (a) đẳng hướng — moment bậc 2 và
(b) Gaussian — moment bậc cao; phần nào có ích cho loại probe nào, và cái giá ẩn (bias minibatch) là bao nhiêu.*

- **H1 (đẳng hướng ↔ regularization):** Với cùng span, khoảng cách accuracy giữa embedding đẳng hướng và bất đẳng
  hướng của linear probe → 0 khi ridge → 0, và tăng theo cường độ ridge × số điều kiện κ(Σ).
  *Thí nghiệm:* biến đổi hậu kỳ embedding đã học (whitening / làm méo phổ có kiểm soát) + dữ liệu tổng hợp. Chạy CPU.
- **H2 (Gaussian ↔ probe phi tuyến):** Huấn luyện LeJEPA với SIGReg-EP vs SIGReg-2moment (VICReg-like):
  linear probe gần như bằng nhau; kNN chênh lệch rõ; embedding của biến thể 2-moment đẳng hướng nhưng không Gaussian
  (đo bằng EP/kurtosis trên hướng ngẫu nhiên). Cần GPU (CIFAR-10/100, ResNet-18).
- **H3 (bias minibatch):** Với batch nhỏ, SIGReg-V làm scale embedding co lại ≈ 1 − 1/N (cộng thêm co do prediction
  loss); bản U-statistic khử được; câu hỏi: có ảnh hưởng accuracy ở N ∈ {16, 32, 64} không?
  *Thí nghiệm:* chứng minh/định lượng + tổng hợp (CPU) + vài run thật (GPU).
- **H4 (tùy chọn, nếu dư compute):** tương quan loss–accuracy giảm mạnh khi cố định λ và số epoch.
