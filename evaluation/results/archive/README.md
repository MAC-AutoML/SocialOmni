# Evaluation archive

Recorded evaluation releases, configurations and source materials:

- [September 23 leaderboard data](leaderboard-20260923.json): data from website commit `07a029d2084052d0cab504a3032697a6e3f6ed7e`.
- [Paper reproducibility package](../../../reproducibility/arxiv-v3/README.md): released metadata, prompts and evaluation artifacts.
- [Qwen3.8 evaluation](../qwen38-omni-flash-20260923/README.md): candidate outputs and initial scoring snapshot.
- [GPT-5.6-Sol panel evaluation](../qwen38-omni-flash-20260923/gpt56-sol/README.md): GPT-5.6-Sol, Gemini 2.5 Pro and Qwen3-Omni scores.
- [Paper and source manifest](../../../docs/papers/README.md): publication files and integrity checks.

Each release records its model identifiers, prompts, scores and evaluation settings.

## Judge history and rescoring

- [December 20 snapshot](leaderboard-20261220.json) preserves the 34-model leaderboard before the DuplexOmni format fallback. Its missing quality scores are intentional.
- [December 21 scoring notes](../native-av-20261220/#duplex) identify the two constrained votes and their effect on the metrics.

Keep each candidate release immutable. Identify it by model revision, generation settings, item IDs and file hash. Store the original How responses (including empty answers) and When decisions once. Preserve the matching evaluation contexts, references and rubric version. Review outputs for sensitive content before publication.

For a new panel, use the [rescoring runner](../../hosted-omni/README.md) with the same inputs and a separate output directory. Keep previous judge IDs, scores and fallback settings. Add a dated set of QGold, QEns and QEns_joint columns for the new panel, joining only on the same candidate release. Leave missing scores blank. A different generation run belongs in a separate row.
