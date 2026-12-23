| Method | Status | WikiText-2 PPL | HellaSwag acc_norm | Prefill tok/s | Decode tok/s | Peak RSS (MiB) | Size (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hf_fp32 | measured | 18.909 | 0.4219 | 375.0 | 22.779 | 3079.0 | 942.3 |
| hf_fp16 | measured | 18.903 | 0.4219 | 338.8 | 19.905 | 2685.6 | 942.3 |
| hf_bf16 | measured | 18.756 | 0.4219 | 866.4 | 29.595 | 2970.9 | 942.3 |
| rtn_int8_g128 | measured | 18.871 | 0.4219 | 354.1 | 20.769 | 4047.9 | 871.5 |
| rtn_int4_g128 | measured | 26.335 | 0.4062 | 400.2 | 24.129 | 4022.3 | 700.9 |
| llamacpp_f16 | measured | 13.301 | 0.5000 | 325.3 | 33.898 | 3432.4 | 948.1 |
| llamacpp_q8_0 | measured | 13.313 | 0.5000 | 1066.7 | 96.247 | 2603.8 | 506.5 |
| llamacpp_q4_k_m | measured | 13.530 | 0.4844 | 265.1 | 52.891 | 2147.4 | 379.4 |
| bnb_int8 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| bnb_nf4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| gptq_int4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| awq_int4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
