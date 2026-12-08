# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Đỗ Việt Anh (cá nhân) · Máy: Windows 11, AMD64 Family 25 Model 80, 6 GB RAM khả dụng (8 GB hệ thống), GPU NVIDIA GeForce RTX 2050 (3370 MiB VRAM trống trên Vulkan1) + AMD Radeon(TM) Graphics · Engine + phiên bản: llama.cpp version 1.1.1-dev (build 13070, commit b40e0def7, Vulkan, `llama-server` / `llama-bench` / `llama-perplexity`)
Model: Qwen3-1.7B (`--tier 8gb`, nhỏ hơn `Qwen3-8B` của đề do giới hạn RAM/VRAM) · Ngày đo: 08/12/2026

## Khuyến nghị

Trên laptop này, cấu hình cho hiệu năng phục vụ tốt nhất dưới SLO (`TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms`) là `llama-server` (`llama.cpp` b13070 Vulkan) với **`-np 1`**, `-c 4096` và bố cục prompt **A** (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Trên **`Qwen3-1.7B-Q4_K_M`**, `-np 1` đạt knee **`1.7` req/s**, goodput tối đa `1.43` req/s và `ITL p50 = 17` ms. Tuy nhiên, **cả `Qwen3-1.7B-Q4_K_M` và `Qwen3-1.7B-Q8_0` đều TRƯỢT gate** đã đặt trước ở Cửa 1 (`KLD` > `0.05` và `top-1` < `90 %`), nên **chưa bản nào đạt chuẩn để ship mặc định**; nếu buộc chọn cấu hình chạy vừa `3370 MiB` VRAM trống để thử nghiệm trên máy này thì dùng `Qwen3-1.7B-Q4_K_M` (trượt gate) ở `-np 1`, hoặc cần chuyển sang model lớn hơn (như `Qwen3-8B` trên máy ≥ 16 GB RAM).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M (trượt gate; chưa đạt chuẩn ship mặc định) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.7 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức chuẩn cho attention đầy đủ (GQA): `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element` (hàm trong `servekit/kv.py` chủ động từ chối model hybrid hoặc MLA để tránh trả số sai). Kết quả tính `f16` (`2` byte/phần tử) cho các config trong `data/configs/`:
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (`28 × 8 × 128`): **`114.688` B/token** (`112.0` KiB/token, **`448.0` MiB** ở `-c 4096`).
- `Qwen3-4B.json` và `Qwen3-8B.json` (`36 × 8 × 128`): **`147.456` B/token** (`144.0` KiB/token, **`576.0` MiB** ở `-c 4096`).
- `Qwen3-14B.json` (`40 × 8 × 128`): **`163.840` B/token** (`160.0` KiB/token, **`640.0` MiB** ở `-c 4096`).

Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, bật `-v`, lấy dòng cấp phát thực tế sau lượt dry "fit" `0.00 MiB`):
- **`f16`** (`-ctk f16 -ctv f16`): tính **`448.00` MiB** · server báo **`448.0` MiB** trên `Vulkan1` (RTX 2050) → lệch **`+0.00 %`**.
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`, `34/32` byte/phần tử): tính **`238.00` MiB** · server báo **`238.0` MiB** → lệch **`+0.00 %`**.

Hai con số khớp tuyệt đối (`0.00 %`) vì `Qwen3` dùng `full_attention` chuẩn ở toàn bộ `28` layer, không có sliding window hay state cố định của mô hình hybrid.

## 2 · Thứ tự prompt

- **Dự đoán trước khi đo:** Đặt dòng thời gian thay đổi ở đầu (bố cục B) sẽ làm mất khớp prefix từ token đầu tiên, nên toàn bộ khối system + 18 tool (~3.000 token) phải prefill lại mỗi lượt; dự đoán TTFT của B chậm hơn A khoảng **10–20 lần**. Dự đoán bật `--cache-reuse 256` sẽ tái sử dụng được phần lớn khối ~3k token phía sau (cứu được B gần về mức A).
- **Kết quả đo thực tế** (`Qwen3-1.7B-Q4_K_M`, 20 lượt sau 1 lượt warm-up, `-np 1`, `-c 8192`, `--n-predict 8`, thêm `ignore_eos=True` để model luôn stream đủ token đo TTFT):
  - **`A·reuse 0`:** TTFT trung vị **`75` ms** (`75.4` ms), `prompt_n` trung vị **`42`** (`42.5`), `cache_n` trung vị **`2990`**.
  - **`B·reuse 0`:** TTFT trung vị **`2088` ms** (`2087.7` ms), `prompt_n` trung vị **`3018`** (`3018.5`), `cache_n` trung vị **`14`**.
  - **`B·reuse 256`:** TTFT trung vị **`2143` ms** (`2142.6` ms), `prompt_n` trung vị **`3018`** (`3018.5`), `cache_n` trung vị **`14`**.
  - **`--trim-demo` (bỏ đoạn ghi chú ở đầu prompt):** với `reuse 0`, lượt bỏ ghi chú mất **`1993` ms** (`prompt_n = 3000`, `cache_n = 3`); với `reuse 256`, TTFT giảm xuống **`391` ms** (`prompt_n = 1`, `cache_n = 3002`).
- **Đối chiếu dự đoán:** B chậm hơn A khoảng **`27,7` lần** (`2087.7 / 75.4` ms), còn cao hơn dự đoán `10–20×`. Nửa sau của dự đoán **sai**: `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn kẹt ở `14` token) vì vòng lặp reuse của `llama.cpp` chỉ bỏ qua token thừa trong cache chứ không bỏ qua token mới đổi của prompt (token giờ thay đổi ở đầu prompt chặn mọi khớp phía sau). `--trim-demo` xác nhận `--cache-reuse 256` chỉ có tác dụng khi prompt mới **cắt bớt** một đoạn đầu so với cache cũ (`cache_n` tăng từ `3` lên `3002`).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `17:34:24`, trước lúc đo `22:35:25`): **`max_mean_kld = 0.05`**, **`min_same_top_pct = 90 %`**, **`max_vi_drop_pts = 5`** điểm %; lý do: Trợ lý vận hành gọi tool và tra mã đơn cần giữ phân phối gần bản gốc (mean KLD ≤ 0.05, trùng top-1 ≥ 90 %) và không tụt quá 5 điểm % trên 30 tác vụ tiếng Việt.

Đo bằng `llama-bench` (`-p 512 -n 128`, lặp `5` lần), KLD (`llama-perplexity`, `8` chunk × `512` token so với `Qwen3-1.7B-BF16.kld` tự tính từ `Qwen3-1.7B-BF16.gguf`) và 30 task tiếng Việt (`vi_tasks.jsonl`, `temperature = 0`, `NO_THINK`):

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | top-1 % | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | 65.7 ± 1.2 | 1826 ± 306 | 0.2339 | 72.79 | 6/30 (20.0 %) | **TRƯỢT** |
| `Qwen3-1.7B-Q8_0` | 1.71 | 47.8 ± 0.6 | 1967 ± 140 | 0.0592 | 86.52 | 5/30 (16.7 %) | **TRƯỢT** |

Quant **tăng tốc pha decode** rõ rệt (`47.8 → 65.7` t/s, nhanh hơn 37 %) vì decode bị giới hạn bởi băng thông bộ nhớ khi đọc toàn bộ weights mỗi token (`1.71 GiB → 1.03 GiB`), và **không tăng tốc pha prefill** (`1826` vs `1967` t/s nằm trong biên độ nhiễu). Cả hai bản đều **TRƯỢT** gate ở Cửa 1 (`Q4_K_M` lệch KLD `0.2339`, `top-1 = 72.79 %`; ngay cả `Q8_0` cũng có `mean KLD = 0.0592 > 0.05`, `top-1 = 86.52 % < 90 %`, với `Mean PPL(base) = 109.49`). Trên 30 task tiếng Việt, điểm cả 2 bản chỉ đạt `6/30` và `5/30` (nhiều câu model xuất `</think>` ở dòng đầu hoặc lặp ký tự khi greedy decoding).

![Quant ladder](../results/quant.svg)

## 4 · Knee

- **Dự đoán trước khi đo:** Với GPU RTX 2050 (~3,3 GiB VRAM trống), tăng từ `-np 1` lên `-np 2` / `-np 4` có thể nâng knee nhờ chạy đồng thời nhiều request, nhưng đổi lại ITL p50 sẽ chậm dần khi nhiều slot cùng decode.
- **Kết quả đo thực tế:** Tải open-loop Poisson (`20` request/mức, cùng seed `22`, `n_predict = 32`, `ignore_eos = true`, shared prefix đã warm-up ở mọi slot), chạy trên `Qwen3-1.7B-Q4_K_M` với dải `--rates 0.22 0.28 0.35 0.50 0.85 1.30 1.70 2.10` (`--stop-factor 7.5`), dưới SLO ghi trước (`TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms`):
  - **`-np 1`** (`-c 4096`): 1 request một mình mất `0.59` s (`TTFT 0.06` s). p95 TTFT theo rate: `0.22/s → 0.75 s`, `0.28/s → 0.72 s`, `0.35/s → 0.87 s`, `0.50/s → 0.91 s`, `0.85/s → 1.38 s`, `1.30/s → 1.29 s`, `1.70/s → 1.84 s`, `2.10/s → 2.71 s` (vượt SLO). **Knee = `1.7` req/s**, goodput tối đa **`1.43` req/s**, **`ITL p50` giữ ổn định ở `17` ms** xuyên suốt mọi mức tải.
  - **`-np 2`** (`-c 8192`): 1 request một mình mất `0.89` s (`TTFT 0.36` s). p95 TTFT theo rate: `0.22/s → 0.63 s`, `0.28/s → 4.56 s` (vượt SLO nên dừng tìm knee tại đây), `0.35/s → 12.29 s`, `0.50/s → 13.16 s`, `0.85/s → 1.73 s`, `1.30/s → 2.98 s`, `1.70/s → 5.15 s` (hàng chờ dài ra), `2.10/s → 10.03 s` (hàng chờ dài ra). **Knee = `0.22` req/s**, goodput tối đa **`0.78` req/s**. Đổi lại khi thêm slot, **`ITL p50` tăng từ `17` ms (`-np 1`) lên `18` ms ở `0.22/s` và `23–27` ms ở `0.28–2.10/s`**.
  - **Thử nghiệm `-np 4` trước đó:** Khi thử `--np 1 2 4`, `-np 4` (`-c 16384`, tổng weights + KV `2.78 GiB` cộng buffer Vulkan vượt `3370 MiB` VRAM trống của RTX 2050) khiến 1 request một mình chậm thành `7.75` s (`TTFT 3.68` s), tại `0.782/s` p95 vọt lên `15.33` s, `ITL p50 = 323` ms và có `8` lỗi timeout, nên đã loại khỏi lượt sweep chính thức.
  - **Giải thích:** Dự đoán ban đầu sai: `-np 1` thắng áp đảo (`1.7` vs `0.22` req/s). Trên GPU laptop 4 GB VRAM và 6 GB RAM khả dụng, chạy 2 slot đồng thời không chỉ làm chậm cả prefill lẫn decode mà trong `results/logs/sweep-np2.log` còn xuất hiện lỗi `failed to allocate memory for prompt cache state: bad allocation` (`cache size limit reduced to 1877.425 MiB`) khi `llama-server` lưu snapshot prompt cache (`~335 MiB`/mục) trên RAM, gây khựng bộ nhớ mạnh ở các mức `0.28–0.50/s`.

![Knee](../results/sweep.svg)

## Giới hạn

1. **Model nhỏ hơn đề bài:** Dùng `Qwen3-1.7B` (`--tier 8gb`) thay cho `Qwen3-8B` vì laptop có `6 GB` RAM khả dụng (`8 GB` phần cứng chia iGPU) và `4 GB` VRAM (`3370 MiB` trống); trên `8B` hoặc máy nhiều RAM/VRAM hơn, tốc độ và thứ tự `-np` có thể khác.
2. **Chất lượng `Qwen3-1.7B` và KLD tự tính:** `Mean PPL(base)` của `Qwen3-1.7B-BF16.gguf` trên `8 chunk × 512 token` của `kld_text.txt` đạt `109.49` và điểm tiếng Việt chỉ đạt `5–6/30` (chế độ `NO_THINK`, greedy decoding làm một số câu bị lặp ký tự hoặc xuất `</think>` ở dòng đầu khiến `extract()` bắt dòng đầu bị sai). Đối chiếu nhanh `llama-perplexity` 2 chunk giữa CPU (`-ngl 0`) và Vulkan (`-ngl 99`) trên `Q8_0` ra cùng một giá trị `196.8671`, cho thấy kết quả này không phải lỗi tính toán của GPU Vulkan mà do đặc tính GGUF/model ở build `b13070`.
3. **Giới hạn RAM ở `-np 2` và VRAM ở `-np 4`:** Cơ chế giữ snapshot prompt cache trên RAM (`--cache-ram`) của `llama-server` tràn `6 GB` RAM khả dụng khi chạy `-np 2` (gây gai p95 tại `0.28–0.50/s`), còn `-np 4` vượt `3370 MiB` VRAM trống của RTX 2050.
4. **Cỡ mẫu & độ dài đo:** Sweep chỉ chạy `20` request mỗi mức rate (`p95` là giá trị thứ 19 nên dễ dao động ngẫu nhiên), `n_predict = 32` cố định, tập KLD nhỏ (`8` chunk), chỉ có `30` task tiếng Việt, chưa đo Cửa 2 (context dài 16k/32k) và chưa thử `KV q8_0` trong sweep.
5. **Chỉnh sửa starter để chạy trên Windows:** Đã sửa `servekit/server.py` (dùng `proc.terminate()` thay `signal.SIGINT` trên Windows và hỗ trợ tìm `.exe` qua `LLAMA_BIN_DIR`), chuẩn hoá đường dẫn/encoding ở `steps/2_prompt_order.py`, `3_quant.py`, `4_sweep.py`, và thêm `ignore_eos=True` trong `steps/2_prompt_order.py` vì `Qwen3-1.7B` dừng ngay ở EOS trong `trim_demo`.
