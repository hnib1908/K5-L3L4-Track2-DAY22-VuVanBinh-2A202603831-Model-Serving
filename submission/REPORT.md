# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Văn Bình (2A202603831) · Máy: Laptop Windows 11 x64, CPU Intel Alder Lake (Family 6 Model 186), RAM 16 GB DDR4, GPU tích hợp Intel(R) Iris(R) Xe Graphics (Vulkan0, 8004 MiB, 7348 MiB khả dụng) · Engine + phiên bản: llama.cpp b13074 (llama-server, Windows x86_64, Vulkan backend)
Model: Qwen3-0.6B (chọn tier nhỏ hơn 8B của đề vì máy không có GPU rời và Vulkan0 giới hạn 8004 MiB) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13074`, backend Vulkan) với bản **`Qwen3-0.6B-Q8_0`**, **`-np 4`** và bố cục prompt **A** (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). `Qwen3-0.6B-Q8_0` **QUA gate** (`mean KLD = 0.0015`, `same-top = 97.5 %`, tiếng Việt `22/30`), còn `Qwen3-0.6B-Q4_K_M` tuy decode nhanh hơn 52 % (`56.1` vs `36.8 t/s`) nhưng **TRƯỢT** cả Cửa 1 lẫn Cửa 3 nên không chọn.

Dưới SLO đã chốt `TTFT p95 ≤ 2.0 s`, `-np 4` là cấu hình duy nhất đạt knee trong dải rate đã đo với **knee = `0.499` req/s** (`p95 TTFT = 1.19 s`, goodput `0.261` req/s), trong khi `-np 1` và `-np 2` đều vượt nhẹ `2.0 s` ngay từ rate `0.332` req/s (`2.51 s` và `2.08 s`). Tuy nhiên, tại `0.499` req/s của `-np 4`, ITL p95 đã lên `115 ms` (vượt ngưỡng `ITL ≤ 100 ms` ở một số request), nên để 100 % request đạt đồng thời cả hai SLO thì tải vận hành an toàn nên giữ quanh `0.332` req/s (`p95 TTFT = 0.60 s`, `ITL p95 = 98 ms`, goodput `0.323` req/s).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.499 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức dùng cho attention chuẩn (GQA):

`bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element` (với `f16` = `2` B, `q8_0` = `34/32` B, `q4_0` = `18/32` B).

| Config | Layers | KV heads | Head dim | B/token (f16) | KiB/token (f16) | MiB @ 4096 | MiB @ 32k |
|---|---|---|---|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114688 | 112 | 448.0 | 3584.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114688 | 112 | 448.0 | 3584.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147456 | 144 | 576.0 | 4608.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147456 | 144 | 576.0 | 4608.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163840 | 160 | 640.0 | 5120.0 |

Đối chiếu với `llama-server` (`Qwen3-0.6B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, cờ `-v`, lấy dòng cấp phát thật sau lượt thử fit):

- **`f16`**: tính `448.00` MiB · server báo `448.00` MiB · lệch **`0.00 %`**.
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`): tính `238.00` MiB · server báo `238.00` MiB · lệch **`0.00 %`**.
- **`q4_0`** (`-ctk q4_0 -ctv q4_0 -fa on`): tính `126.00` MiB · server báo `126.00` MiB · lệch **`0.00 %`**.

Hai con số khớp tuyệt đối (`0.00 %` lệch) vì dòng Qwen3 dùng full attention chuẩn (GQA) ở mọi layer, không có sliding window, không có layer tuyến tính (hybrid) hay nén latent (MLA); hàm trong `servekit/kv.py` chủ động từ chối các kiến trúc hybrid/MLA/sliding-window thay vì trả về số sai.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: B sẽ chậm hơn A khoảng 5–10 lần do phần giờ thay đổi nằm ngay đầu prompt làm mất toàn bộ prefix cache phía sau; kỳ vọng bật `--cache-reuse 256` sẽ tái sử dụng được phần lớn khối system + 18 tool phía sau và kéo TTFT của B xuống gần bằng A.

Kết quả đo thực tế (`Qwen3-0.6B-Q4_K_M.gguf`, 20 lượt, `-np 1`, `-c 8192`, `--n-predict 8`, bỏ lượt warm-up):

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| `A·reuse 0` | 210 | 216 | 42.5 | 2990 |
| `B·reuse 0` | 5670 | 5712 | 3018.5 | 14 |
| `B·reuse 256` | 5652 | 5700 | 3018.5 | 14 |

Kết quả **khớp ở nửa đầu và trái hoàn toàn ở nửa sau dự đoán**:
- **B chậm hơn A tới 27.1 lần** (`5670 ms` vs `210 ms`): ở bố cục A, `cache_n = 2990` nên server chỉ phải prefill lại trung vị `42.5` token (giờ + câu hỏi ở cuối); ở bố cục B, token giờ thay đổi ngay đầu prompt làm mất prefix cache (`cache_n` chỉ còn `14`), buộc phải tính lại `3018.5` token mỗi lượt.
- **`--cache-reuse 256` không cứu được B** (`5652 ms`, `cache_n = 14`, `prompt_n = 3018.5` gần như y hệt `B·reuse 0`). Lý do là cơ chế cache-reuse chỉ dịch chuyển để bỏ qua phần thừa nằm trong cache cũ, chứ không bỏ qua được token mới khác biệt ở đầu prompt mới — một token giờ thay đổi ở đầu chặn toàn bộ phần khớp phía sau.
- Kiểm chứng thêm với **`--trim-demo`** (prompt mới *bỏ hẳn* đoạn ghi chú ca trước ở đầu thay vì đổi token): với `reuse 0`, yêu cầu `new` mất `5301 ms` (`cache_n = 3`, `prompt_n = 3000`); khi bật `reuse 256`, TTFT tụt xuống còn `458 ms` (`cache_n = 3002`, `prompt_n = 1`), nhanh hơn **11.6 lần**.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `19:40:58`, trước khi đo lúc `20:04:18`): `mean KLD ≤ 0.05`, `trùng token đầu ≥ 90 %`, `tụt điểm tiếng Việt ≤ 5 điểm %`. Lý do: Trợ lý Vận hành cần gọi tool và trích xuất chính xác mã đơn, biển số, giờ giao hàng nên yêu cầu phân phối sát bản 16-bit và giữ vững độ chính xác trên 30 tác vụ tiếng Việt.

Đo trên `Qwen3-0.6B` (`llama-bench -p 512 -n 128 -r 5`, KLD 8 chunk × 512 token so với `Qwen3-0.6B-BF16.kld`, 30 task LogiX tiếng Việt):

| Bản | GiB | `tg128` (t/s) | `pp512` (t/s) | Mean KLD | Same-top (%) | PPL ratio | Điểm VN (/30) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 56.1 ± 0.2 | 1152 ± 9 | 0.0583 | 85.3 | 1.0419 | 16/30 (53.3 %) | TRƯỢT |
| `Qwen3-0.6B-Q8_0` | 0.60 | 36.8 ± 0.2 | 709 ± 4 | 0.0015 | 97.5 | 1.0002 | 22/30 (73.3 %) | QUA |
| `Qwen3-0.6B-BF16` | 1.12 | 21.5 ± 0.1 | 658 ± 4 | 0.0000 | 100.0 | 1.0000 | 21/30 (70.0 %) | QUA |

- **Quant tăng tốc pha nào:** Quant tăng tốc rất mạnh pha **decode** (`21.5 → 36.8 (+71 %) → 56.1 t/s (+161 %)`) vì decode bị nghẽn băng thông bộ nhớ (mỗi token sinh ra phải đọc toàn bộ trọng số từ RAM DDR4). Ở pha **prefill**, giữa `BF16` (`658 t/s`) và `Q8_0` (`709 t/s`) chênh không nhiều (+7.8 %); riêng `Q4_K_M` tăng lên `1152 t/s` trên iGPU Intel Iris Xe (do iGPU không có matrix core và không hỗ trợ BF16 phần cứng, đồng thời bị giới hạn băng thông DDR4 dùng chung).
- **Kết quả gate:** `Qwen3-0.6B-Q8_0` đạt chuẩn cả Cửa 1 (`KLD 0.0015 ≤ 0.05`, `same-top 97.5 % ≥ 90 %`) và Cửa 3 (`22/30`, không tụt so với BF16 `21/30` — chênh +1 câu nằm trong nhiễu của tập 30 câu). `Qwen3-0.6B-Q4_K_M` **trượt cả hai cửa**: KLD `0.0583 > 0.05`, top-1 `85.3 % < 90 %`, và điểm tiếng Việt tụt `16.7` điểm % (chỉ đúng `16/30`, sai nhiều ở cộng giờ/khối lượng và quy tắc COD/quá tải).

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson (`seed = 22`, `burstiness = 1.0`), `20` request mỗi mức rate, cố định `n_predict = 32` (`ignore_eos = true`), `prefix = shared` đã warm-up đủ mọi slot trước khi đo, `-c = 4096 × -np`, trên `Qwen3-0.6B-Q8_0.gguf`. SLO đã chốt trước: `TTFT p95 ≤ 2.0 s` và `ITL ≤ 100 ms`.

| `-np` | Rate (req/s) | p95 TTFT (s) | ITL p50 / p95 (ms) | Achieved (req/s) | Goodput (req/s) | Đạt cả 2 SLO (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.332 | 2.51 | 40 / 44 | 0.324 | 0.275 | 85 % |
| 1 | 0.499 | 3.11 | 40 / 43 | 0.478 | 0.358 | 75 % |
| 1 | 0.665 | 4.63 | 41 / 46 | 0.561 | 0.112 | 20 % |
| 1 | 0.831 | 7.51 | 41 / 43 | 0.599 | 0.120 | 20 % |
| 2 | 0.332 | 2.08 | 56 / 66 | 0.324 | 0.291 | 90 % |
| 2 | 0.499 | 2.49 | 61 / 71 | 0.479 | 0.407 | 85 % |
| 2 | 0.665 | 3.13 | 66 / 73 | 0.623 | 0.499 | 80 % |
| 2 | 0.831 | 4.06 | 67 / 77 | 0.682 | 0.205 | 30 % |
| 2 | 0.997 | 6.06 | 68 / 74 | 0.720 | 0.144 | 20 % |
| 4 | 0.332 | 0.60 | 66 / 98 | 0.323 | 0.323 | 100 % |
| 4 | 0.499 | 1.19 | 82 / 115 | 0.474 | 0.261 | 55 % |
| 4 | 0.665 | 3.08 | 115 / 151 | 0.585 | 0.029 | 5 % |
| 4 | 0.831 | 7.52 | 96 / 103 | 0.596 | 0.119 | 20 % |

- **Knee theo TTFT p95 ≤ 2.0 s:** `-np 1` = `None` (chưa đạt ngay từ `0.332` req/s với `2.51 s`), `-np 2` = `None` (sát ngưỡng ở `0.332` req/s với `2.08 s`), **`-np 4` = `0.499` req/s** (`p95 TTFT = 1.19 s`, ổn định).
- **Cái giá của việc thêm slot (ITL):** Thêm slot giúp giảm mạnh thời gian chờ xếp hàng (ở `0.332` req/s, `p95 TTFT` giảm từ `2.51 s → 2.08 s → 0.60 s`), nhưng đổi lại **ITL tăng gần gấp đôi** khi nhiều slot chạy song song trên cùng băng thông DDR4 của iGPU: ITL p50 tăng từ `40 ms` (`-np 1`) lên `56–68 ms` (`-np 2`) và `66–115 ms` (`-np 4`). Vì ITL chậm lại, tại chính knee TTFT của `-np 4` (`0.499` req/s), `ITL p95` lên `115 ms` làm goodput giảm còn `0.261` req/s (thấp hơn goodput max `0.499` req/s của `-np 2` ở `0.665` req/s khi tính theo tỉ lệ request đạt cả hai SLO, dù `-np 2` lúc đó vượt TTFT p95).

![Knee](../results/sweep.svg)

## Giới hạn

1. **Dùng model nhỏ hơn đề (`Qwen3-0.6B` thay cho `Qwen3-8B`):** Laptop không có GPU rời và iGPU Intel Iris Xe có trần cấp phát Vulkan `8004 MiB` (không chứa trọn `Qwen3-8B-Q8_0` nặng ~8.7 GiB). Trên `8B`, tốc độ và knee sẽ thấp hơn nhiều, đồng thời mức suy giảm chất lượng của `Q4_K_M` có thể khác (model lớn thường ít nhạy cảm với quant 4-bit hơn model 0.6B).
2. **Dải rate tự chọn trong Task 4 bắt đầu từ `0.332` req/s:** Chưa đo các mức thấp hơn (như `0.15–0.25` req/s), nên chưa xác định được giá trị knee cụ thể của `-np 1` và `-np 2` (đặc biệt `-np 2` ở `0.332` req/s chỉ vượt SLO 0.08 s).
3. **Cỡ mẫu và độ dài cố định trong sweep:** Mỗi mức rate chỉ có `20` request (p95 là giá trị lớn thứ 19/20 nên dễ có dao động mẫu) và ép `n_predict = 32` (`ignore_eos = true`), chưa phản ánh độ biến thiên độ dài câu trả lời thực tế của Trợ lý Vận hành.
4. **Phạm vi đánh giá gate:** Chưa đo Cửa 2 (needle-in-a-haystack ở context dài 16k/32k). Tập văn bản KLD nhỏ (`8` chunk × `512` token từ dữ liệu synthetic LogiX) và tập việc thật chỉ có `30` câu tiếng Việt nên chênh lệch ±1 câu giữa `Q8_0` (`22/30`) và `BF16` (`21/30`) chưa đủ ý nghĩa thống kê.
5. **Điều kiện máy và phiên bản engine:** Đo trên laptop Windows dùng chung RAM hệ thống khi vẫn còn tiến trình nền, dùng `llama.cpp b13074` (Vulkan) mới hơn bản `b12977` nêu trong README, và đã vá nhẹ starter script để tìm `.exe` trong `LLAMA_BIN_DIR`, đọc UTF-8 và dừng tiến trình bằng `terminate()` trên Windows.
