# Học phần Các Hệ Thống Thông Minh

**Lớp học phần:** 22Nh15

**Đề tài:** Isotropic Gaussian as a Training Signal, Not a Geometry: A Small-Scale Audit of LeJEPA

**Thành viên:** Phạm Nhật Khoa (GitHub: [@phamnhatkhoa2506](https://github.com/phamnhatkhoa2506))

## Giới thiệu

Kiểm chứng mục tiêu Gauss đẳng hướng 𝒩(0, I) của LeJEPA ([Balestriero & LeCun, 2025](https://arxiv.org/abs/2511.08544)) bằng cài đặt lại trên PyTorch (ResNet-18, CIFAR-10/100) và bốn giả thuyết:

- **H1:** đẳng hướng có tối ưu cho linear probe không (Mệnh đề 1–2).
- **H2:** khớp toàn bộ phân phối (EP) có hơn khớp 2 mômen (2M) không, và có phải nhờ hình dạng Gauss.
- **H3:** ước lượng SIGReg trên minibatch co embedding về 1 − 1/n; U-statistic sửa chệch (Mệnh đề 3–4).
- **H4:** loss huấn luyện có dự đoán accuracy giữa các run không.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/lejepa_mini/` | Cài đặt LeJEPA: SIGReg (EP, 2M, EJB; V/U), mô hình, huấn luyện, đánh giá |
| `experiments/` | Thí nghiệm mô phỏng (CPU), phân tích hậu kiểm, vẽ hình |
| `tests/` | Kiểm thử đơn vị |
| `kaggle/` | Notebook chạy trên Kaggle/Colab (GPU T4) |
| `results/` | Số liệu đã chạy (metrics, log); không gồm features và checkpoint |
| `figures/` | Hình trong báo cáo |
| `report/` | Báo cáo (`Pattern.docm`, mẫu LNCS) và script sinh báo cáo |
| `presentation/` | Slide thuyết trình (`LeJEPA_H1_H3.pptx`) |
| `docs/giai_thich/` | Sổ tay giải thích lý thuyết (HTML) |

## Cài đặt

```bash
pip install -r requirements.txt   # torch bản CUDA: xem https://pytorch.org
```

## Chạy

Chạy từ thư mục gốc. Lệnh `python -m lejepa_mini...` cần `src` trong `PYTHONPATH`
(bash: `export PYTHONPATH=src`; PowerShell: `$env:PYTHONPATH="src"`).

**1. Kiểm thử**

```bash
python -m pytest tests
```

**2. Thí nghiệm mô phỏng (CPU, vài phút)**

```bash
python experiments/h3_synthetic.py       # H3 -> results/synthetic/h3_*.json
python experiments/h1_synthetic.py       # H1 -> results/synthetic/h1.json
python experiments/plot_synthetic.py     # -> figures/
```

**3. Huấn luyện LeJEPA (cần GPU, CIFAR tự tải về `data/`)**

```bash
python -m lejepa_mini.train --run smoke                      # chạy thử nhanh, dữ liệu giả
python -m lejepa_mini.train --run h2m_ep_s0 --out results/runs --data-root data
python -m lejepa_mini.train --run h3_U_n16 --set epochs=10   # ghi đè tham số
```

Tên run định nghĩa trong `src/lejepa_mini/configs.py`: `h2m_{ep,2m}_s{0,1,2}` (H2), `h3_{V,U}_n{8,16,32,64,256}` (H3), `h2s_*` (quét λ), `h2o_ejb`, `h2r_c100_*`.
Kết quả nằm ở `results/runs/<run>/` (`metrics.json`, `log.jsonl`, `features.npz` nếu có).

**4. Phân tích hậu kiểm (CPU)**

```bash
python experiments/h2_aggregate.py                                       # bảng H2
python experiments/h4_analysis.py                                        # H4
python experiments/h1_posthoc.py --features results/runs/h2m_ep_s0/features.npz --tag ep_s0
python experiments/h2b_posthoc.py --features results/runs/h2m_2m_s0/features.npz --tag 2m_s0
```

`h1_posthoc` và `h2b_posthoc` cần `features.npz` từ bước 3 (không có sẵn trong repo vì dung lượng lớn).

**5. Báo cáo và slide**

```bash
python report/build_report.py            # -> report/Pattern.docm
python report/export_pdf.py              # -> report/BaoCao.pdf (cần WPS Office trên Windows, PyMuPDF)
python presentation/make_figs.py         # hình cho slide
node presentation/build_slides.js        # -> presentation/LeJEPA_H1_H3.pptx (cần: npm i pptxgenjs)
```
