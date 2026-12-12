| Variant | Size (MiB) | pp512 tok/s | tg128 tok/s | p50 ms | p95 ms | Val PPL | Test EM | ROUGE-L | Judge (1-5) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-F16 | 948 | 297.4 | 26.6 | 2799 | 2994 | 6.780 | 24.2% | 0.043 | 1.77 | 2206 |
| ft-F16 | 948 | 303.6 | 29.9 | 2790 | 3024 | 7.100 | 59.4% | 0.693 | 3.95 | 2254 |
| ft-Q8_0 | 506 | 1397.8 | 70.0 | 1155 | 1288 | 7.123 | 57.6% | 0.678 | 3.90 | 1426 |
| ft-Q4_K_M | 379 | 464.6 | 50.5 | 1727 | 1911 | 7.276 | 56.4% | 0.666 | 3.65 | 966 |

- Hardware: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs), GPU: none; backend CPU, 4 threads.
- llama.cpp `d264076740`; generated 2026-12-09T12:54:51+00:00 from repo commit `45a34e6`.
- Latency: 30 test prompts, 64 forced output tokens each, one request at a time via llama-server `/v1/chat/completions`.
- Quality: 165 held-out test questions, temperature 0. Judge: 60 answers per variant scored by `Phi-4-mini-instruct Q4_K_M (bartowski GGUF @7ff82c2)`.
- Perplexity: llama-perplexity on the val split text, ctx 512.
