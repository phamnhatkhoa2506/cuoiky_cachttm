# Nhật ký thí nghiệm

## Ngày 1 — 2026-11-30

**Mã nguồn** (`src/lejepa_mini/`): sigreg (EP V/U, VCReg 2M, EJB, chunk), model (ResNet-18 CIFAR + MLP projector
512→2048→2048→64), augment (GPU, SimCLR-CIFAR), data, evaluate (linear std/raw, kNN cos/L2, kernel NW), diagnostics,
configs (registry ~40 run), train (resume checkpoint, log.jsonl, metrics.json).

**Quyết định cài đặt (có lý do):**
- SIGReg theo **bản chính thức** (`galilai-group/lejepa`, repo cũ `rbalestr-lab/lejepa`): t ∈ [0, 3], 17 điểm,
  trọng số trapezoid nhân đôi (đối xứng) × e^{-t²/2}, nhân N. Khác Alg. 1 của paper ([−5, 5]); test xác nhận hai cách
  trùng nhau khi quadrature đủ mịn.
- Nhánh 2M = lớp `VCReg` chính thức: n·mean²/var + (var−1)²/(2/(n−1)). EJB = `ExtendedJarqueBera` chính thức.
- Chunk-n cho H3: thống kê = trung bình khoảng cách trên các chunk × **N đầy đủ** ⇒ chỉ đổi bias/variance của bộ ước
  lượng, không đổi trọng số của số hạng quần thể.
- Recipe tham khảo MINIMAL.md chính thức (ViT-S/8, imagenette): λ=0.02, V=4, proj_dim=16, lr=2e-3, bs=256, AdamW
  wd=5e-2, online probe LayerNorm+Linear. Mình dùng proj_dim=64 (Table 1d của paper: 64 tốt nhất), λ mặc định 0.05.

**Unit test:** 17/17 pass (`python -m pytest tests -q`, ~14 phút trên CPU, phần lớn là smoke train).
Bao gồm: khớp code chính thức (EP, VCReg, EJB), U không chệch & V chệch đúng Thm 6, Rademacher chuẩn hóa: VCReg ≈ 0 còn
EP phát hiện, Prop. 1 (bất biến OLS), pipeline end-to-end.

**Kaggle:** quota 29.5 GPU-h còn lại (reset 2026-12-05). Pilot đã push: `pnk123456/lejepa-mini-pilot` (private, T4,
internet on) — 4 run: lr ∈ {5e-4, 1e-3, 2e-3} × 20 ep, collapse λ=0 × 10 ep.

**Lưu ý lý thuyết mới (H1):** Prop. 1 cần ZᵀZ khả nghịch (n ≥ K). Khi n < K, ngay cả ridge→0 (nghiệm min-norm, tương
đương GD từ 0) vẫn phụ thuộc tọa độ ⇒ đẳng hướng có tác dụng qua *implicit* regularization. Thí nghiệm H1-synthetic
có n=32 < K=64 để thể hiện điều này.

**Kết quả H1-synthetic** (`results/synthetic/h1.json`, K=64, σ=0.5, 300 lần lặp; excess risk, γ=0 là đẳng hướng):

| task | n | risk λ→0 (γ=0 / γ=2) | risk tuned-λ (γ=0 / 1 / 2) |
|---|---|---|---|
| iso | 32 | 0.761 / 1.421 | 0.646 / 0.781 / 0.962 |
| iso | 128 | 0.256 / 0.256 | 0.179 / 0.192 / 0.204 |
| iso | 512 | 0.0358 / 0.0358 | 0.0344 / 0.0348 / 0.0350 |
| top | 32 | 0.753 / 0.484 | 0.643 / 0.226 / 0.141 |
| top | 512 | 0.0366 / 0.0366 | 0.0350 / 0.0220 / 0.0120 |
| bottom | 32 | 0.767 / 2.406 | 0.651 / 0.994 / 1.000 |
| bottom | 512 | 0.0360 / 0.0360 | 0.0346 / 0.0356 / 0.0358 |

⇒ Khớp dự đoán: (i) n > K: λ→0 cho rủi ro **bằng hệt** mọi γ (P1.1); (ii) n < K: khác nhau (min-norm phụ thuộc tọa độ);
(iii) tuned-λ: task prior đẳng hướng → đẳng hướng tốt nhất; label nằm ở hướng phương sai lớn → bất đẳng hướng **tốt hơn
nhiều** (0.64 → 0.14 ở n=32); nằm ở hướng phương sai nhỏ → tệ hơn (= Lemma 1 của paper, trường hợp xấu nhất);
(iv) mọi khác biệt co về 0 khi n tăng. n=64=K là đỉnh nội suy (double descent), λ=1e-6 chưa đủ nhỏ ⇒ bỏ khỏi hình chính.

**Kết quả H3-synthetic (bản nhanh):**
- Part A — argmin_s E[SIGReg_V] với **đúng quadrature chính thức** (t∈[0,3], 17 điểm) và tích phân chính xác:
  n=4: 0.744 (1−1/n=0.750), 8: 0.874 (0.875), 16: 0.9374 (0.9375), 32…1024: trùng 1−1/n đến 4 chữ số. ⇒ Prop. 3 rất chính xác.
- Part B (embedding tự do kiểu Fig. 6, 300 bước): **thiết kế hỏng** — với minibatch nhỏ mỗi điểm hầu như không được cập nhật
  nên std chưa hội tụ (1.47 → 1.23 từ khởi tạo 1.5). Thay bằng encoder tuyến tính, chỉ SIGReg (λ=1).
- Part C (LeJEPA tuyến tính, λ=0.05, noise 0.5): std cuối V n=8: **0.866**, U n=8: **0.985**; n=256: V 0.980, U 0.984.
  ⇒ Phân rã được: co do bias của bộ ước lượng (≈1/n, U khử được) + co do lực kéo invariance (~1.5–2%, U không khử).
- Đang chạy bản đầy đủ B+C (2 seed, 2000 bước).

## Ngày 2 — 2026-12-01

**Pilot Kaggle:** chạy > 3 giờ (ước tính ban đầu ~1 giờ) — Kaggle không trả log khi kernel đang chạy, phải đợi xong mới
biết sec/epoch và có đủ 2 GPU hay không. Poll lại mỗi 5 phút.

**Lý thuyết — tổng quát hóa Prop. 3:** với trọng số w(t)=e^{-bt²}, s* = 1 − 2(1+b)/(3n) + O(n⁻²)
(B'(1)/L''(1) = 2a/3 với a = b+1). Trọng số của LeJEPA (b=½) cho hằng số **đúng bằng 1**. Kiểm tra số (tích phân trên
[−15,15]): n(1−s*) = 0.833 / 1.000 / 1.334 / 2.004 với b = 0.25 / 0.5 / 1 / 2 (dự đoán 0.833 / 1 / 1.333 / 2).

**Báo cáo:** `report/` (NeurIPS 2025 style, chế độ preprint), `main.tex` + `refs.bib`; biên dịch sạch bằng
`latexmk -pdf main.tex` (MiKTeX cục bộ), hiện 6 trang. Đã viết: Background, Theory 3.1–3.3 (Prop. 1–4), chứng minh
appendix A, Setup (phần lớn), Results H1-synthetic. Còn TODO: Intro, Results thực nghiệm GPU, Discussion.
**Hình:** `experiments/plot_synthetic.py` → `figures/h1_synthetic.pdf`, `h3_theory.pdf`, `h3_toy.pdf`.

### Kết quả pilot (Kaggle T4×2, `results/runs/pilot_*`)

| run | sec/epoch | backbone linear (std) | kNN cos | kernel | proj linear | proj eff. rank |
|---|---|---|---|---|---|---|
| lr 5e-4, 20 ep | 56.8 | 72.3 | 68.4 | 70.1 | 66.6 | 59.5 / 64 |
| lr 1e-3, 20 ep | 52.4 | 75.0 | 72.1 | 73.4 | 69.8 | 59.9 / 64 |
| **lr 2e-3, 20 ep** | 50.8 | **77.6** | **73.8** | **75.2** | 71.9 | 52.9 / 64 |
| λ = 0, 10 ep | 53.9 | 40.2 | 36.8 | 35.0 | 24.2 | collapse: z_std 1e-3, backbone eff. rank 1.1 |

- **Thời gian:** ~52 s/epoch (V=4, batch 256, AMP) ⇒ 50 ep ≈ 45 phút, 100 ep ≈ 1.5 giờ/run (+~80 s đánh giá cuối).
  2 GPU chạy song song đúng như thiết kế. 3.5 giờ wall-clock chủ yếu là **xếp hàng** trên Kaggle (lastRunTime 18:11 UTC);
  phiên thật ~1 giờ, trong đó **26 phút tải CIFAR** từ server Toronto ⇒ sửa: gắn dataset Kaggle
  `pankrzysiu/cifar10-python`, `fedesoriano/cifar100` (data.load copy từ /kaggle/input), DATA chuyển sang /tmp
  (không lưu 341 MB dữ liệu vào Output nữa).
- **Quyết định:** lr = 2e-3 (tốt nhất, trùng recipe chính thức); 50 ep cho sweep/H3, 100 ep cho H2-main (giữ nguyên kế hoạch).
- **Ngân sách tính lại:** sweep 8×0.75 + H3 14×0.75 + H2-main 6×1.5 + C100 2×1.5 + EJB 0.75 ≈ **29 GPU-h ≈ 15 giờ phiên**
  (2 GPU song song), thấp hơn 42 GPU-h đã duyệt ⇒ còn chỗ cho ViT-Tiny.
- z_std của projector trong lúc train (batch 256) ≈ 0.99, trên test (BN eval) ≈ 1.02–1.03.
- **H3 tách khỏi sweep:** cố định λ = 0.05 (mặc định của paper) ⇒ chạy song song với sweep.
- Đã push 2 kernel (01/12 ~02:35): `lejepa-mini-h2-sweep` (8 run, ~3 giờ) và `lejepa-mini-h3` (14 run, ~5.5 giờ), thứ tự
  xen kẽ cặp (V/U, EP/2M) để nếu kernel chết giữa chừng vẫn có cặp so sánh đầy đủ.

**H1-posthoc:** `experiments/h1_posthoc.py` — ridge classifier qua SVD (cả đường λ một lần), λ chọn bằng LOO dạng đóng
(đã kiểm tra khớp brute-force đến 1e-16), λ→0, oracle; few-shot {1,5,10,100,all}×10 lần; độ thẳng hàng nhãn–PC.
Chạy thử trên đặc trưng giả: đúng như Prop. 1 (shot ≥ 100: λ→0 bằng nhau mọi γ; shot nhỏ < K: khác nhau).

## Ngày 4 — 2026-12-04

**Kaggle:** cả 2 kernel xong (sweep 3.05 h, H3 5.85 h). Tải về `results/dl_h2_sweep/`, `results/dl_h3/`.
Quota Kaggle hết đến 2026-12-05 ⇒ hôm nay dùng **Colab CLI** (`colab`, launcher `kaggle/colab/<name>_launch.py`
sinh bởi `make_notebook.py --colab`: ghi package vào /content/lejepa_work, chạy hàng đợi ở tiến trình nền, log
`queue_<name>.log`, kết quả `results_<name>.zip` → `colab download`).

### H2 sweep (50 ep, seed 0, backbone; val = linear_std tốt nhất theo wd trên 5k val)

| λ | EP val | EP test lin | EP kNN cos | 2M val | 2M test lin | 2M kNN cos |
|---|---|---|---|---|---|---|
| 0.02 | **85.1** | **84.4** | **82.7** | **83.1** | **82.9** | **80.7** |
| 0.05 | 83.3 | 83.1 | 81.0 | 81.9 | 81.1 | 78.0 |
| 0.1 | 80.2 | 80.2 | 77.4 | 78.4 | 78.1 | 74.5 |
| 0.2 | 75.8 | 75.6 | 72.9 | 73.2 | 72.7 | 68.3 |

- Đơn điệu: λ nhỏ hơn tốt hơn cho cả hai; EP > 2M ở mọi λ (lin +1.5–3, kNN +2–4.6). Khoảng cách kNN lớn hơn linear
  ⇒ khớp hướng H2 (cần seed để khẳng định).
- λ = 0.02 nằm ở **biên lưới** ⇒ thêm λ = 0.01 cho cả EP và 2M (chạy trên Colab hôm nay) trước khi chốt DECISIONS.

### H3 (50 ep, λ = 0.05, chunk n cho SIGReg, batch tối ưu 256) — backbone linear / kNN cos

| n | V | U |
|---|---|---|
| 8 | 66.2 / 58.9 | 67.6 / 60.6 |
| 16 (3 seed) | 71.25±0.2 / 64.5 | 72.1±0.5 / 65.6 |
| 32 | 75.4 / 70.4 | 75.4 / 70.9 |
| 64 | 77.8 / 74.1 | 78.7 / 74.5 |
| 256 | 83.1 / 80.7 | 83.3 / 80.7 |

- n nhỏ hại mạnh (−17 điểm ở n=8). U ≥ V ở mọi n nhỏ (+0.9 ± ~0.4 ở n=16 qua 3 seed, +1.4 ở n=8), ~0 ở n=256 ⇒
  hiệu chỉnh độ chệch có ích nhưng **không** giải thích phần lớn mất mát ⇒ phương sai của ước lượng/ít mẫu mới là chính.
- Nhiễu run-to-run: `h3_V_n256` 83.14 vs `h2s_ep_l0.05` 83.07 (cùng config) ⇒ ~0.1 điểm.
- U chậm hơn ~10% (57 vs 52 s/epoch).

### Colab: bổ sung λ = 0.01 (chốt λ)

- Lần 1 (13:01) **mất kết quả**: laptop ngủ ⇒ vòng theo dõi dừng ⇒ Colab free thu hồi VM trước khi tải zip.
  Sửa: `kaggle/colab_poll.py` (ping 5 phút/lần, giữ Windows không ngủ, tải snapshot sau mỗi run, tự `colab stop`).
- Lần 2 (18:14–20:29, 1×T4, ~58 s/epoch + ~24 phút tải CIFAR từ Toronto): `results/dl_h2_sweep_ext/runs/`.

| λ | EP val / lin / kNN cos | 2M val / lin / kNN cos |
|---|---|---|
| 0.01 | 84.7 / 84.4 / 82.4 | 83.1 / 83.1 / 80.8 |
| 0.02 | **85.1** / 84.4 / 82.7 | **83.1** / 82.9 / 80.7 |

- Bình nguyên ở 0.01–0.02. **Chốt λ = 0.02 cho EP và 2M** (EP: argmax val; 2M: hoà ⇒ chọn cùng λ với EP để so sánh
  sạch). `DECISIONS` cập nhật (cả lamb_ejb = 0.02, không sweep).
- Notebook `kaggle/h2_main.ipynb` + `kaggle/push/h2_main/` đã sinh (9 run: h2m EP/2M × 3 seed, C100 EP/2M, EJB 50 ep;
  ~12.75 GPU-h ≈ 6.5 h trên T4×2). Dataset `fedesoriano/cifar100` có đủ `train/test/meta` (pickle gốc). **Push khi
  quota Kaggle reset (12-05).**

## Ngày 5 — 2026-12-05

**Colab (Kaggle chưa dùng được):** GPU `lejepa` chạy `h2m_ep_s0`, `h2m_2m_s0` (100 ep, λ=0.02, lưu features) →
`results/dl_h2m_s0/`; CPU `h3syn` chạy `h3_synthetic.py --parts BC` → `results/synthetic_colab/`. Kaggle còn lại 7 run
(h2m seed 1–2, C100 ×2, EJB).

### H4 (`experiments/h4_analysis.py` → `results/posthoc/h4.json`, `figures/h4.pdf`) — 28 run, 137 checkpoint

| nhóm | điểm/run | pooled ρ | best C(α) | trong cùng epoch | partial (λ, epoch) |
|---|---|---|---|---|---|
| EP tất cả (checkpoint) | 107/22 | −0.73 | −0.75 @ α=0.30 | −0.79 | −0.69 |
| EP full-batch V (sweep+pilot+n256) | 42/9 | −0.86 | **−0.97 @ α=0.30** | −0.87 | −0.59 |
| EP H3 (λ, epoch cố định, đổi n/V/U) | 14/14 | −0.78 | — | −0.78 | — |
| 2M tất cả | 25/5 | −0.95 | −0.99 @ α=0.15 | −0.96 | −0.84 |

- **Tái hiện paper:** nhóm full-batch có |ρ| 0.86 → 0.97 khi chia λ^0.3 (paper: ~0.85 → 0.99 với α≈0.4).
- **Dự đoán gốc của H4 KHÔNG đúng:** tương quan trong cùng epoch (−0.79) không thấp hơn pooled ⇒ số epoch không
  phải là confound chính. Nhóm "cùng λ + cùng epoch" quá ít điểm (5 điểm, lẫn pilot 20 ep có lịch lr khác) ⇒ không kết luận.
- **Chỗ loss thực sự gãy (confound do cấu hình estimator / λ):**
  1. SIGReg chunk n với V: sig ≈ 260/n (8→32.1, 16→16.6, 32→8.35, 64→4.08) — đúng độ chệch O(1/n) của Prop. 3
     (chuẩn hoá nhân batch N=256). Với U: sig ≈ 0 (−0.28…0.35). Cùng acc ~71–72% (n=16) nhưng loss V ≈ 0.9 vs U ≈ 0.1
     ⇒ **loss không so sánh được giữa các estimator/n**; xếp hạng trong V đúng "vì lý do sai" (độ chệch ∝ 1/n
     trùng hướng với việc n nhỏ làm hại accuracy). Trong U, tín hiệu đến từ inv (ρ(inv, acc) = −1.00).
  2. λ = 0: loss thấp nhất (≈ 0) nhưng acc 40% (sụp đổ); C(α) không định nghĩa được.
- Kết luận dự kiến cho paper: loss của LeJEPA là tín hiệu chọn mô hình tốt **khi cùng estimator và λ > 0**; nó không
  bất biến với cách ước lượng SIGReg. Cập nhật lại khi có H2-main (3 seed ⇒ kiểm tra được ρ giữa các seed).

## Ngày 5–7 — 2026-12-05 → 12-07: sự cố Colab, H3 full, H2-main seed 0, H1-posthoc

**Sự cố (bài học, đã ghi vào memory):**
- 12-05 ~13:30 Claude Code tự tắt 2 watcher vì RAM laptop cạn → không ping → VM GPU bị thu hồi (13:48–14:30)
  ⇒ mất `h2m_2m_s0` ở epoch ~31 (`h2m_ep_s0` đã tải kịp lúc 13:20). Tạo GPU mới lúc đó báo "Service Unavailable"
  (hết quota GPU free trong ngày).
- Watcher H3 viết lại bằng bash: Git Bash đổi `/content/...` thành `C:/Program Files/Git/content/...` → tải lỗi nhưng
  vẫn `colab stop` ⇒ mất kết quả H3 lần 1. Sửa: `kaggle/colab_watch_h3syn.py` (gọi colab từ Python, chỉ stop khi file
  về đủ và khác rỗng). Chạy lại 12-05 23:01 → 12-06 02:04 (10 785 s), OK.
- `h2m_2m_s0` chạy lại 12-07 01:40 → 03:45 trên Colab T4, OK (`results/dl_h2m_2m_s0/`).

### H3 synthetic full (2 seed, 2000 bước) → `results/synthetic/h3_{B,C}.json`, hình `h3_theory.pdf`, `h3_toy.pdf`
(bản quick cũ ở `results/synthetic/quick_backup/`). std embedding sau huấn luyện (mục tiêu 1), trung bình 2 seed:

| n | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| B (chỉ SIGReg) V | .749 | .881 | .941 | .971 | .988 | .997 | .995 |
| dự đoán 1 − 1/n | .750 | .875 | .938 | .969 | .984 | .992 | .996 |
| B U | 1.001 | 1.003 | 1.005 | .996 | 1.005 | 1.004 | .998 |
| C λ=0.02 V / U | — | .855/.969 | .905/.965 | .933/.963 | .954/.966 | — | .957/.961 |
| C λ=0.05 V / U | — | .866/.993 | .925/.986 | .959/.989 | .972/.987 | — | .980/.982 |
| C λ=0.2 V / U | — | .879/.999 | .933/1.001 | .969/.994 | .984/.998 | — | .993/.996 |

- V co đúng 1 − 1/n (sai khác ≤ 0.006); U không co ở mọi n. Có invariance (C): V vẫn co mạnh khi n nhỏ, U gần
  như không phụ thuộc n; co ~0.96 ở λ=0.02 (cả V lẫn U, n lớn) là do invariance, không phải độ chệch estimator.

### H2-main seed 0 (CIFAR-10, ResNet-18, 100 ep, λ=0.02)

| probe | EP `h2m_ep_s0` | 2M `h2m_2m_s0` | Δ |
|---|---|---|---|
| linear_std (backbone) | **.8747** | .8542 | +2.05 |
| kNN cos / kNN L2 | **.8670 / .8527** | .8411 / .8304 | +2.59 / +2.23 |
| kernel | **.8592** | .8398 | +1.94 |
| proj linear / proj kNN cos | **.8456 / .8433** | .8156 / .8096 | +3.00 / +3.37 |
| backbone eff. rank / PR | 101.7 / 47.2 | 86.6 / 42.6 | |
| train time (T4) | 5534 s | 5148 s | |

- EP > 2M ở mọi probe, khoảng cách lớn nhất ở kNN trên projector (đúng chỗ SIGReg tác động) — ủng hộ H2. 1 seed;
  seed 1–2 + C100 + EJB chờ Kaggle (cần sinh lại `h2_main` với 7 run, bỏ cặp s0).

### H1-posthoc (`experiments/h1_posthoc.py` → `results/posthoc/h1_{ep_s0,2m_s0}.json`, ~21 / 13 phút CPU)
Ridge probe, λ chọn bằng LOO (không dùng nhãn test), biến đổi phổ γ (0 = whitening/đẳng hướng, 1 = gốc):

| γ | 1-shot EP / 2M | 5-shot | 10-shot | 100-shot | full 50k |
|---|---|---|---|---|---|
| 0 | .203 / .201 | .309 / .298 | .392 / .383 | .801 / .781 | .863 / .840 |
| 0.5 | .412 / .405 | .630 / .607 | .712 / .689 | .834 / .814 | .862 / .840 |
| 1 | .524 / .496 | .689 / .653 | .754 / .756 | .839 / .816 | .861 / .839 |
| 2 | .549 / .504 | .739 / .718 | .787 / .763 | .839 / .816 | .862 / .840 |

- Full data: bất biến với γ (Prop. 1) ✔. Few-shot: whitening phá hỏng probe (1-shot 52% → 20%) vì nhãn nằm ở vài PC
  đầu: top 5% PC chứa 98.5% (EP) / 98.2% (2M) between-class scatter; Spearman(eigenvalue, Fisher ratio) .87 / .89.
  ⇒ phổ không đẳng hướng là một prior có ích; LOO chọn đúng λ (gần oracle) ở γ ≥ 1.
- H4 chạy lại với 30 run: kết luận không đổi (full-batch V: |ρ| .91 → .98 @ α=0.30; 2M .97 → .99).

## Ngày 7 — 2026-12-07: 7 run H2 còn lại chuyển sang Colab (2 tài khoản song song)

- `colab_poll.py`: thêm `--account` (acc1 = keyring OAuth, acc2 = ADC, skill colab-multi-account) và stdout UTF-8
  (watcher từng crash vì ký tự `│` trong output colab trên console cp1252).
- acc1 `h2_c10` (16:48): `h2m_ep_s1` xong (`results/dl_h2_c10/runs/`); VM bị thu hồi 19:05 khi `h2m_2m_s1` ở ep 5
  (nhiều khả năng hết quota GPU ngày). Còn thiếu: `h2m_2m_s1`, `h2m_ep_s2`, `h2m_2m_s2`, `h2o_ejb`.
- acc2 `h2_c100` (18:40 → 22:25): cả 2 run xong (`results/dl_h2_c100/runs/`).

| run | linear | kNN cos | kNN L2 | kernel | proj lin | proj kNN | eff. rank |
|---|---|---|---|---|---|---|---|
| `h2m_ep_s1` (C10) | .8745 | .8649 | .8510 | .8612 | .8464 | .8471 | — |
| `h2r_c100_ep` | **.5862** | **.5484** | **.5011** | **.5418** | **.5073** | **.4921** | 124.7 |
| `h2r_c100_2m` | .5646 | .5164 | .4892 | .5164 | .4485 | .4419 | 112.2 |

- EP seed 1 ≈ seed 0 (lin .8745 vs .8747) ⇒ nhiễu giữa seed nhỏ (~0.2 điểm).
- CIFAR-100: EP > 2M ở mọi probe (+2.2 lin, +3.2 kNN cos, +5.9 proj lin) — tái hiện kết quả H2 của CIFAR-10,
  khoảng cách còn lớn hơn ở projector.

## Ngày 8 — 2026-12-08: xong toàn bộ run GPU của H2 (Colab, 5 tài khoản)

**Sự cố & sửa trong `kaggle/colab_poll.py`:**
- VM bị thu hồi giữa run (acc5 ở ep 88, acc3 lúc 03:49) ⇒ thêm **checkpoint backup**: watcher tải `ckpt.pt` (+ log
  cắt tới epoch của ckpt) mỗi 10 epoch về `results/resume/<run>/`.
- `--launch --run <run>`: tạo session + (nếu có ckpt) **upload chia mảnh 40 MB** (upload 200 MB một lần bị reset
  kết nối), ghép + kiểm tra kích thước trên VM, rồi chạy queue; `train.py` tự resume. Exec lần đầu trên VM mới đôi khi
  chết (WebSocket closed) ⇒ thử lại tối đa 3 lần, kiểm tra `queue_<name>.log` để không chạy trùng.
- Tài khoản hết GPU: "Service Unavailable" / "Allocation refused (precondition failed)" ⇒ đổi tài khoản.
- 14:06–16:05: acc1 `h2m_2m_s1` (từ đầu), acc5 `h2o_ejb` (từ đầu, 50 ep), acc3 `h2m_2m_s2` (**resume từ ep 70**;
  log 0–99 liên tục, lin .8538 vs seed 0 .8542 ⇒ resume không làm lệch kết quả). Cả 3 session đã stop, đã kiểm tra.

### H2 chính — CIFAR-10, 100 ep, λ = 0.02, 3 seed (`experiments/h2_aggregate.py` → `results/posthoc/h2_summary.json`, `figures/h2.pdf`)

| probe / chẩn đoán | EP | 2M | EP − 2M (paired) | p (paired t, df=2) |
|---|---|---|---|---|
| backbone linear (std) | **87.28 ± 0.32** | 85.50 ± 0.17 | +1.78 ± 0.26 | .007 |
| backbone kNN cos | **86.53 ± 0.16** | 84.11 ± 0.11 | +2.41 ± 0.16 | .002 |
| backbone kNN L2 | **85.22 ± 0.10** | 83.21 ± 0.16 | +2.01 ± 0.25 | .005 |
| backbone kernel | **86.07 ± 0.13** | 83.90 ± 0.07 | +2.17 ± 0.20 | .003 |
| proj linear | **84.67 ± 0.13** | 81.87 ± 0.27 | +2.80 ± 0.21 | .002 |
| proj kNN cos | **84.59 ± 0.23** | 81.04 ± 0.09 | +3.55 ± 0.16 | .001 |
| backbone eff. rank | 101.9 ± 0.9 | 87.9 ± 1.2 | +13.9 | .002 |
| proj EP distance | .0019 | .0127 | | |
| proj \|excess kurtosis\| | 0.33 | 2.34 ± 0.23 | | |

- **H2 được ủng hộ:** EP > 2M ở mọi probe, mọi seed; khoảng cách lớn hơn ở kNN (+2.4) so với linear (+1.8), và lớn
  nhất ở projector (+3.6 kNN) — nơi SIGReg tác động trực tiếp. 2M khớp moment 1–2 nhưng projector lệch Gauss rõ
  (|kurt| 2.3 vs 0.3). CIFAR-100 (1 seed) cùng chiều, khoảng cách lớn hơn (+2.2 lin, +3.2 kNN, +5.9 proj lin).

### EJB (50 ep, seed 0) so với EP / 2M cùng ngân sách (run sweep λ = 0.02)

| | EP | 2M | EJB |
|---|---|---|---|
| backbone linear / kNN cos | **84.4 / 82.7** | 82.9 / 80.7 | 78.1 / 75.3 |
| proj linear / kNN cos | **80.5 / 80.2** | 78.5 / 78.2 | 72.6 / 74.6 |
| backbone eff. rank | 61.5 | 63.8 | 49.2 |
| proj EP dist / \|kurt\| | .0031 / 0.33 | .0078 / 1.86 | **.0012 / 0.14** |

- EJB kém nhất (−6 lin, −7 kNN so với EP) dù khớp moment bậc 3–4 tốt nhất (projector "Gauss nhất" theo chẩn đoán)
  ⇒ khớp moment cao không đủ; phù hợp nhận định Thm 3–4 (gradient moment bậc cao kém ổn định). Online probe EJB
  chậm hẳn ngay từ đầu (55% vs ~68% ở ep 10). 1 seed ⇒ ghi rõ giới hạn.

### H1-posthoc nhiều seed (EP s0–s2, 2M s0–s2; `results/posthoc/h1_*.json`)
- Lặp lại trên mọi seed: full 50k bất biến với γ (EP 86.0–86.3, 2M 83.7–84.5); whitening (γ=0) 1-shot ≈ 20%
  (vs 50–56% ở γ ≥ 1), 10-shot ≈ 38–39% (vs 76–79%). Ở γ = 0 EP ≈ 2M ⇒ lợi thế few-shot của EP (+4–5 điểm 1-shot)
  nằm trong cấu trúc phổ. Top 5% PC chứa 98.0–98.7% between-class scatter; Spearman(eig, Fisher) .87–.89.

### H4 chạy lại (37 run) — sửa lỗi gộp dataset
- Lần chạy đầu gộp cả 2 run CIFAR-100 ⇒ pooled ρ tụt (full-batch −0.94 → −0.67) vì acc C100 ~56% ở mức loss tương
  tự C10. Bản thân điều này là một ví dụ confound kiểu H4 (loss không so sánh được giữa dataset). Sửa
  `h4_analysis.py`: các nhóm chỉ dùng CIFAR-10 (35 run).
- CIFAR-10: full-batch V pooled −0.94 → **−0.98 @ α = 0.25–0.30**; 2M −0.98 → −0.99 @ 0.15; EP all −0.85.
  Ô "cùng λ + cùng epoch" chỉ 4 điểm/nhóm (3 seed + 1 run 50 ep), seed lệch nhau ~0.3 điểm ⇒ nhiễu, không kết luận.

**Trạng thái:** đủ số liệu GPU cho H1–H4. Còn lại: H2b-posthoc (tùy chọn), hình cuối, điền TODO trong paper,
checkpoint Ngày 10 với user trước khi viết.

### H2b-posthoc (`experiments/h2b_posthoc.py` → `results/posthoc/h2b_*.json`, `figures/h2b.pdf`; ~2.3 h CPU)
Giữ **nguyên hiệp phương sai** (whiten → T → re-whiten → nhân Σ^{1/2}; eff. rank không đổi), chỉ đổi độ Gauss. Mọi T
là song ánh (không mất thông tin nhãn). De-Gauss: quay ngẫu nhiên + sign·|u|^p (p = 0.5, 1.5, 2, 3). Gauss hoá:
RBIG 1/3/10 vòng. 6 bộ feature (EP, 2M × 3 seed), probe: logreg (wd 1e-4), kNN cos/L2 (k=20). Mean ± sd qua 3 seed.

Projector z (64-d, nơi SIGReg tác động):

| T | EP lin / kNN cos | 2M lin / kNN cos | \|kurt\| EP / 2M (whitened) |
|---|---|---|---|
| orig | 84.61 / 84.59 | 81.84 / 81.04 | 0.28 / 1.85 |
| pow0.5 | 83.87 / 84.33 | 81.16 / 81.02 | 0.20 / 0.81 |
| pow2 | 83.69 / 83.97 | 80.59 / 80.73 | 0.89 / 4.70 |
| pow3 | 81.63 / 83.04 | 78.01 / 79.76 | 2.54 / 9.11 |
| RBIG10 | 84.42 / 84.68 | 81.62 / **81.29** | 0.22 / **0.41** |

- **Dự đoán H2b ("linear không đổi, kNN theo độ Gauss") KHÔNG đúng:**
  1. Làm méo (pow3) hại **linear nhiều hơn kNN** (EP: −3.0 vs −1.5).
  2. Gauss hoá projector của 2M (|kurt| 1.85 → 0.41, EP-dist 0.011 → 0.002 ≈ mức của EP) chỉ tăng kNN +0.25 (cos) /
     +0.37 (L2), đóng < 10% khoảng cách ~3.5 điểm với EP; linear −0.2.
  3. EP + pow2 (|kurt| 0.89) vẫn hơn 2M gốc (|kurt| 1.85) ~2.9 kNN ⇒ khoảng cách không do hình dạng biên.
- ⇒ **Lợi thế EP > 2M không nằm ở độ Gauss của embedding cuối cùng (xét hậu kỳ), mà ở feature mà mạng học được** khi
  SIGReg-EP là tín hiệu huấn luyện (backbone eff. rank 103 vs 88). Khớp với EJB: projector "Gauss nhất" nhưng acc
  thấp nhất. Kết luận cho paper: Gauss hoá có ích như **regularizer khi train**, không phải như thuộc tính hình học
  giúp kNN.
- **Backbone h (512-d, rất bất đẳng hướng):** RBIG giữ linear (86.8) nhưng phá kNN (cos 86.5 → 76.6, L2 85.2 → 67).
  Kiểm tra: tăng sàn trị riêng khi whiten (1e-5 → 1e-3 → 1e-2) ⇒ kNN cos sau RBIG3 76.1 → 77.2 → 82.1 ⇒ do phép
  quay + biến đổi biên trộn các hướng phương sai ~0 (nhiễu) vào cấu trúc lân cận. Ghi là caveat; kết quả chính
  lấy ở projector. pow trên h: cùng xu hướng như z (linear tụt ≥ kNN).
