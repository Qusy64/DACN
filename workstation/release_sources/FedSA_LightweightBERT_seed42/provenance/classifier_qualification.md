# LightweightBERT architecture clarification

Date: 2026-10-29 (Asia/Saigon). Read-only clarification for the active FedTGP
benchmark; no backbone, notebook, or training configuration changed.

## Verified paper simplification

`Paper/Fed-CALiBER.pdf`, Section IV-A, PDF pages 5-8 (printed 172388-172391),
specifies a reduced BERT encoder: four layers, hidden dimension 256, four
attention heads, FFN intermediate dimension 1024, and GELU. Table 2 on PDF
page 7 reports approximately 3.4 million parameters and a model around 13 MB.
Complete PDF pages 6-7 were rendered and visually inspected; Figure 8 shows
the four-block encoder structure.

For comparison, Google's original BERT-Base has 12 layers, hidden dimension
768, 12 attention heads, and about 110 million parameters:
https://github.com/google-research/bert#pre-trained-models.
The smaller dimensions are therefore an actual simplification relative to
BERT-Base, not a claim that the model is as inexpensive as the benchmark MLP.

## Current benchmark implementation

FedTGP's embedded LightweightBERT class is a verbatim copy of
`centralized_train_src/models/lightweight_bert.py`. Its four encoder layers,
256-dimensional hidden states, four heads, and 1024-dimensional FFN match
the paper's reduced encoder dimensions. The CIC configuration has 3,200,390
parameters. It is not the 110-million-parameter BERT-Base.

The complete pipeline is a controlled project adaptation, however:

| Detail | Fed-CALiBER paper | Current canonical benchmark |
| --- | --- | --- |
| Inputs | Formatted CAN-message strings, byte-level BPE vocabulary 1000, maximum 32 tokens | Numeric windows of 16 frames, projected from 8 CIC or 7 Trust features |
| Embeddings | Token, position and token-type embeddings | Continuous input projection, learned CLS and position embeddings |
| Initialization/training | Normal-CAN masked-language-model pretraining followed by fine-tuning | Supervised benchmark training from model initialization |
| Classification interface | CLS representation to final class layer | Additional 128-D Linear/BN/GELU/dropout projection and canonical class head |

Accordingly, claims that the benchmark reproduces the entire original
Fed-CALiBER classifier pipeline exactly are too strong. The verified claim is
that it preserves the reduced encoder dimensions in the user's standardized
IoV backbone. No architecture adjustment is inferred or authorized by this
clarification.

This distinction does not establish the cause of a measured runtime. In the
current FedTGP benchmark, each of 100 private client models evaluates the shared
281,633-window test set, yielding 28,163,300 model/window predictions per round.
A compact encoder can still be expensive at that volume. The earlier measured
1393.3-second BERT round is user-reported and was not independently profiled.

Evidence: `scratch/fedcaliber_architecture_check/results.json` and the rendered
paper pages. Notebook SHA-256 remained
`fa43908a30aaff57efe5dda8922eddc5bc594e4a5c51861fc4d73d040167c01a`.
