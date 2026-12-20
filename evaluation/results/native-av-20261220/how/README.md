# How responses and judge scores · 2026-12-21

This release preserves 1,152 forced responses from nine checkpoints. Of these, 78 were empty and scored zero without judge calls. The remaining 1,074 received 3,222 scores. The [evaluation notes](../README.md) describe the settings and the [manifest](manifest.json) identifies the model revisions and original answer file hashes.

| Checkpoint | Original answers | Standard votes | Additional votes |
|---|---|---|---|
| DuplexOmni | [128 answers](duplex/answers.json) | [160 votes](duplex/standard-votes.json) | [2 Gemini format fallbacks](duplex/gemini-schema-votes.json) |
| WeMM-Video-2B | [128 answers](wemm2/answers.json) | [384 votes](wemm2/standard-votes.json) | — |
| WeMM-Video-4B | [128 answers](wemm4/answers.json) | [384 votes](wemm4/standard-votes.json) | — |
| WeMM-Video-9B | [128 answers](wemm9/answers.json) | [384 votes](wemm9/standard-votes.json) | — |
| WeMM-Video-35BA3B | [128 answers](wemm35/answers.json) | [384 votes](wemm35/standard-votes.json) | — |
| Gemma 4 E2B IT | [128 answers](gemma2/answers.json) | [372 votes](gemma2/standard-votes.json) | — |
| Gemma 4 E4B IT | [128 answers](gemma4/answers.json) | [384 votes](gemma4/standard-votes.json) | — |
| Gemma 4 12B IT | [128 answers](gemma12/answers.json) | [384 votes](gemma12/standard-votes.json) | — |
| Nemotron 3 Nano Omni 30B-A3B Reasoning (BF16) | [128 answers](nem30/answers.json) | [384 votes](nem30/standard-votes.json) | — |

## Reading the files

Each model directory uses the item IDs from the [public contexts and references](../../../hosted-omni/judge-contexts.json). Keep answer strings unchanged, including whitespace, repetitions and empty strings. Each standard vote maps a judge ID to a score of 0, 25, 50, 75 or 100. An empty vote map indicates that no judge was called.

For DuplexOmni only, add the two values in `gemini-schema-votes.json` as the missing `gemini-3.8-flash` votes for the matching IDs. These used the same judge and rubric with a constrained JSON output format. The other two judges each scored both responses zero. The original standard file preserves the missing votes.

Average the three votes per nonempty item, then average all 128 item scores including zeros to obtain QGold. QEns and QEns_joint also require the original When decisions, which are outside this How-only release.

## Rescoring a fixed set of answers

Verify the files with `shasum -a 256 -c SHA256SUMS` from this directory. Join answers to the public contexts by item ID. For each new judge panel, save a separate dated score file keyed by answer file hash, item ID and judge ID. Record the rubric, model versions, settings and any format fallback. Keep previous votes and answers unchanged. This permits new quality judgments without rerunning the candidate model.

See the [scoring protocol](../../../hosted-omni/README.md) for the full runner input requirements. Treat generated text as untrusted data.
