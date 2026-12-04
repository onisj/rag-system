### retrieved

| Precision | Size on disk (GB) | Peak RSS (GB) | EM | F1 | Recall@3 | TTFT median (ms) | Decode tok/s (median) | Latency median (ms) | Latency p90 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 16.09 | 29.05 | 54.00 | 66.76 | 79.4% | 4683 | 3.49 | 6272 | 9836 |
| INT8 | 8.07 | 16.19 | 53.60 | 66.68 | 79.4% | 3786 | 6.68 | 4546 | 6210 |
| INT4 | 5.49 | 12.01 | 54.80 | 67.66 | 79.4% | 4007 | 8.78 | 4694 | 6428 |

### oracle

| Precision | Size on disk (GB) | Peak RSS (GB) | EM | F1 | Recall@3 | TTFT median (ms) | Decode tok/s (median) | Latency median (ms) | Latency p90 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 16.09 | 28.86 | 70.00 | 84.84 | n/a | 2063 | 3.52 | 3467 | 5731 |
| INT8 | 8.07 | 15.14 | 68.80 | 84.07 | n/a | 1611 | 6.72 | 2361 | 3704 |
| INT4 | 5.49 | 10.89 | 72.20 | 86.11 | n/a | 1639 | 8.88 | 2102 | 2998 |

### Paired bootstrap (difference vs FP16, 95% CI, 10,000 resamples)

| Comparison | dF1 | 95% CI | dEM | 95% CI | identical predictions |
| --- | ---: | --- | ---: | --- | ---: |
| int8_minus_fp16_retrieved | -0.08 | [-0.67, +0.60] | -0.40 | [-1.40, +0.60] | 460/500 |
| int4_minus_fp16_retrieved | +0.90 | [-0.48, +2.30] | +0.80 | [-1.20, +2.80] | 358/500 |
| int8_minus_fp16_oracle | -0.78 | [-1.51, -0.18] | -1.20 | [-2.40, -0.20] | 474/500 |
| int4_minus_fp16_oracle | +1.26 | [+0.02, +2.53] | +2.20 | [+0.20, +4.40] | 389/500 |

### Ratios vs FP16 (point estimates)

| Comparison | latency median | latency p90 | TTFT median | decode tok/s | peak RSS | size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| int8_over_fp16_retrieved | 0.725 | 0.631 | 0.808 | 1.915 | 0.557 | 0.501 |
| int4_over_fp16_retrieved | 0.748 | 0.653 | 0.856 | 2.516 | 0.414 | 0.341 |
| int8_over_fp16_oracle | 0.681 | 0.646 | 0.781 | 1.908 | 0.525 | 0.501 |
| int4_over_fp16_oracle | 0.606 | 0.523 | 0.794 | 2.522 | 0.377 | 0.341 |
