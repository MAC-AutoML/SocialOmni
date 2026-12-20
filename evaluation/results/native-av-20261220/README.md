# Native audio-video evaluation · 20 December 2026

[Original How responses and per-item judge scores](how/) for all nine checkpoints.

All nine checkpoints used the [SocialOmni protocol](../../hosted-omni/README.md) with both audio and video cut at the query time. Each run includes 2,000 Who decisions, 200 When decisions and 128 forced How responses. We used temperature 0.3, top-p 1 and a maximum of 8,192 generated tokens.

The standard judges were Gemini 3.8 Flash, Qwen3.8-Omni-Flash and GPT-5.6-Sol. Empty responses contribute zero without judge calls. Each nonempty response requires all three valid scores. QEns is undefined when coverage is zero. DuplexOmni used a constrained Gemini output format for 2 of 162 scores.

## Output checks

Invalid classification answers count as incorrect. The counts below include empty answers. We did not extract guesses from free-form responses.

| Model | Who invalid | When invalid | How empty | Valid votes | Covered / 128 | Who macro-F1 | When macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DuplexOmni | 1962 | 185 | 74 | 162 | 7 | 3.16 | 9.09 |
| WeMM-Video-2B | 0 | 0 | 0 | 384 | 107 | 82.53 | 68.09 |
| WeMM-Video-4B | 1 | 0 | 0 | 384 | 10 | 88.98 | 31.36 |
| WeMM-Video-9B | 0 | 0 | 0 | 384 | 57 | 90.13 | 54.98 |
| WeMM-Video-35BA3B | 0 | 0 | 0 | 384 | 28 | 90.05 | 41.27 |
| Gemma 4 E2B IT | 1569 | 1 | 4 | 372 | 3 | 17.60 | 28.86 |
| Gemma 4 E4B IT | 103 | 0 | 0 | 384 | 62 | 40.57 | 56.37 |
| Gemma 4 12B IT | 1862 | 2 | 0 | 384 | 0 | 7.84 | 26.67 |
| Nemotron 3 Nano Omni 30B-A3B Reasoning (BF16) | 0 | 0 | 0 | 384 | 101 | 73.81 | 68.13 |

## Checkpoints

Gemma 4 received consecutive audio segments of up to 30 seconds in the same turn. WeMM used the native video and audio processor. Nemotron used vLLM with the soundtrack enabled. DuplexOmni used its offline Thinker for text output. These scores measure fixed-time decisions and responses. They do not measure live interruption latency.

### duplex

DuplexOmni produced 54 nonempty How responses, requiring 162 judge scores. Two highly repetitive responses contained 12,283 and 32,740 characters but only 4 and 7 distinct characters, respectively. For both responses, Gemini 3.8 Flash repeatedly returned text outside the permitted score set (0, 25, 50, 75, 100). On December 21, we kept the original responses, rubric and judge model and constrained Gemini to return a JSON score from the same five values for these two items only. Gemini gave both items (video_0048 and video_0053) 100, while each other judge gave both 0. These two votes affect QGold only. Neither item was predicted YES, so neither enters QEns or QEns_joint. The other 160 scores are unchanged. [Original snapshot](../archive/leaderboard-20261220.json)

[MuyeHuang/DuplexOmni](https://huggingface.co/MuyeHuang/DuplexOmni) · Revision `b8a5ff6395ae51460d0402424fbd3359614a901a`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| DuplexOmni | 1.50 | 6.50 | 10.48 | 30.95 | 5.47 | 1.69 |

### wemm2

[WeChat-Vision/WeMM-Video-2B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-2B) · Revision `8583a6e4b34054cf621f5c35627205dd1900f6da`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| WeMM-Video-2B | 82.80 | 72.00 | 34.05 | 33.33 | 83.59 | 27.86 |

### wemm4

[WeChat-Vision/WeMM-Video-4B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-4B) · Revision `7d6cfb7435d2d5a093c77743de60cb4af20b9e6e`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| WeMM-Video-4B | 88.90 | 36.00 | 61.33 | 46.67 | 7.81 | 3.65 |

### wemm9

[WeChat-Vision/WeMM-Video-9B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-9B) · Revision `73ef86e67f650a12434c31e6c086b1db869f63fc`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| WeMM-Video-9B | 90.15 | 55.00 | 79.43 | 76.02 | 44.53 | 33.85 |

### wemm35

[WeChat-Vision/WeMM-Video-35BA3B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-35BA3B) · Revision `00986cc45b89f77a9722dcf7b9ce568b9131d89c`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| WeMM-Video-35BA3B | 89.95 | 42.50 | 75.72 | 71.73 | 21.88 | 15.69 |

### gemma2

[google/gemma-4-E2B-it](https://modelscope.cn/models/google/gemma-4-E2B-it) · Revision `8d46078a6a7635da2771a051ca04d8df6d390454`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B IT | 11.60 | 37.00 | 18.88 | 36.11 | 2.34 | 0.85 |

### gemma4

[google/gemma-4-E4B-it](https://modelscope.cn/models/google/gemma-4-E4B-it) · Revision `7be97628b8d5b94ab7bf249ef6ede14d17defd5c`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B IT | 42.55 | 56.50 | 46.74 | 44.09 | 48.44 | 21.35 |

### gemma12

[google/gemma-4-12B-it](https://modelscope.cn/models/google/gemma-4-12B-it) · Revision `6bd9baf071810824d4691d4306bba306a65f0009`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 12B IT | 4.85 | 36.00 | 52.67 | — | 0.00 | 0.00 |

### nem30

[nv-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16](https://modelscope.cn/models/nv-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) · Revision `503fb7a4c9e64a8b8f072a8fe435feca06397d24`

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
|---|---:|---:|---:|---:|---:|---:|
| Nemotron 3 Nano Omni 30B-A3B Reasoning (BF16) | 74.00 | 71.00 | 34.70 | 33.75 | 78.91 | 26.63 |
