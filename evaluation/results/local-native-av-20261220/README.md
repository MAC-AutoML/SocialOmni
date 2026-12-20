# SocialOmni native audio-video results · 2026-12-20

Both models received the [official prompts and audio-video prefixes](../../hosted-omni/README.md). Local inference used one frame per second with 16 kHz audio, temperature 0.3, top-p 1 and seed 1234. The model saw only the portion up to the query time. How generation ran on all 128 gold-positive items regardless of the When prediction.

| Model | Who | When | QGold | QEns | Cov+ | QEns_joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gander | 79.95 | 36.50 | 68.82 | 91.67 | 1.56 | 1.43 |
| Sage-Interaction | 80.60 | 36.00 | 64.84 | 75.00 | 0.78 | 0.59 |

Gemini 3.8 Flash, Qwen3.8-Omni-Flash and GPT-5.6-Sol each scored all 128 responses per model. QGold covers all 128. QEns covers only the gold-positive items where the model predicted YES. The small QEns sample sizes below make comparisons sensitive to individual responses.

## Gander

[Gander](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent) used the offline Thinker with [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) as its base.

- Who scored 1,599/2,000 with macro-F1 81.64. The official parser could not map 87 outputs to a valid option. They count as incorrect.
- When scored 73/200 with macro-F1 27.92. QEns covers 2 of 128 gold-positive items.

## Sage-Interaction

[Sage-Interaction](https://github.com/InternLM/Sage-Interaction) used the speech template with audio generation disabled.

- Who scored 1,612/2,000 with macro-F1 80.51.
- When scored 72/200 with macro-F1 27.07. QEns covers 1 of 128 gold-positive items.
