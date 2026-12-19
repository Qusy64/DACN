# SIoV-IDS / EX-LSTM classifier: paper review and source-code availability

Date: 2026-11-03 (Asia/Saigon).

## Scope and conclusion

The user selected the next classifier for understanding, not implementation.
Reviewed only the supplied paper and public source-availability evidence.
No classifier code, FL source or notebook was created or modified. No training
or benchmark was performed. No new FL method was selected.

Paper: Muddasar Laghari, Yuanchang Zhong, Muhammad Junaid Tahir and Muhammad
Adil, "SIoV-IDS: SDN-enabled zero-trust framework for explainable intrusion
detection in IoVs using Variational Autoencoders and EX-LSTM," Journal of
Network and Computer Applications 245 (January 2026), article 104389.
DOI: https://doi.org/10.1016/j.jnca.2025.104389.
Available online 13 November 2025 according to the supplied PDF.

The proposed detector is VAE feature encoding followed by an EX-LSTM classifier
described as bidirectional LSTM processing with attention and a softmax output.
SHAP explains predictions; SDN and SOC components handle deployment/response.
Algorithm 1 explicitly identifies the procedure as centralized. The paper does
not supply a federated aggregation/training algorithm for this classifier.

The high-level mechanism is understandable. The publication is insufficient
to certify a unique exact implementation: sequence construction, recurrent
cell equations, directionality, attention output and losses have missing or
conflicting specifications. A generic BiLSTM plus attention would not by itself
establish exact reproduction of this particular EX-LSTM.

## Evidence inspected

- Local file: `Paper/2026_Laghari_SIoV_IDS_CICIoV2024.pdf`, 14 pages.
- Text extracted from all pages. All PDF URI annotations inspected for code,
  repository and availability links.
- Complete PDF pages 4-7 rendered and visually inspected: Eqs. (1)-(24),
  Figure 2, Algorithm 1, implementation prose and Table 2.
- Complete PDF page 13 visually inspected: conclusion, authorship, competing
  interests and data availability.
- Publisher's indexed article records verified the title, DOI and authors:
  https://www.sciencedirect.com/science/article/pii/S1084804525002863
  and its `/abs/pii/` variant. Direct page opening returned HTTP 403; a complete
  live publisher supplement inventory was not independently accessible.
- Public searches used the exact title, DOI, SIoV-IDS/SIoV-DS variants,
  EX-LSTM, author name/email and GitHub/Zenodo/Code Ocean terms.

Evidence directory: `scratch/laghari_classifier_review/`, containing extracted
text, metadata, URI annotations, rendered pages and availability-check record.

## How the model is intended to work

Conceptual inference path:

`single packet features -> preprocessing -> VAE encoder -> latent representation
-> EX-LSTM recurrent processing -> attention -> dense softmax -> class`

The decoder supports VAE reconstruction training. The diagram feeds encoded
features to the classifier, rather than using reconstruction error as the
attack decision. The precise encoder output used at classifier inference
(sampled latent versus posterior mean) is not stated.

### 1. Preprocessing and input unit

Section 4.3 describes mean imputation, removal of remaining NaNs and duplicates,
categorical LabelEncoder, StandardScaler, and one-hot class labels. The data
remain imbalanced. It explicitly states packets are processed individually,
rather than assembled into multi-packet windows.

CIC-IoV2024 has eight input features; Edge-IIoTset2022 has 46. Table 3 lists six
CIC classes: benign, DoS, RPM, Speed, Steering Wheel and Gas. A gear attack is
mentioned in narrative/figure labels but does not appear as a separate Table 3
CIC row. The eight specific input column names are not itemized in Table 2.

Algorithm 1 specifies 70% train+validation, 30% test, then an 80/20 split within
the first portion, implying 56% train / 14% validation / 30% test overall.
The specification is silent on a temporal versus random split procedure and
the exact fit scope for preprocessing statistics. Do not interpret that
silence as authorization to fit transformations on test data.

### 2. VAE representation

Sections 3.1.1 and 4.1 / Table 2 describe:

| Component | Stated structure |
| --- | --- |
| Input | Eight CIC or 46 Edge-IIoT features |
| Encoder hidden layer | Dense64, ReLU |
| Distribution heads | Mean32 and log-variance32 in Table 2 |
| Latent sample | Reparameterization: z = mean + std * epsilon, epsilon Gaussian |
| Decoder hidden layer | Dense64, ReLU |
| Reconstruction output | Sigmoid; Table 2 gives eight output units |
| Detailed training description | Adam, ten epochs, batch32, MSE + KL divergence |

The VAE learns a stochastic representation from which the decoder reconstructs
the packet features. The authors intend this transformation to reduce direct
exposure of raw inputs. A stochastic encoder does not by itself establish a
formal privacy guarantee; the paper's Table 8 also acknowledges residual
model-inversion risk.

For CIC, latent32 is wider than input8. Therefore it should be described as a
learned encoding, rather than assumed to be dimensionality reduction for that
dataset.

### 3. EX-LSTM detector

The method section gives forward and backward recurrent branches with input,
forget and output gates, cell states and hidden states. Eqs. (16)-(17) add
input-gate-weighted combinations of adjacent/current hidden states.

Section 4.1 and Table 2 list stacked recurrent layers with 64 and 32 units,
ReLU activation and `return_sequences=True`, followed by a custom attention
layer, dropout rate .3 and a class-count-sized softmax output. Table 2 does
not specify whether these layer sizes are per direction or whether both
layers use bidirectional wrappers.

The stated attention computes a dot-product score between forward and backward
hidden states at each sequence position, then softmax-normalizes those scores
across positions. It is intended to prioritize useful parts of the recurrent
representation. Eq. (21) writes Dense applied to attention weights directly;
the paper does not explicitly give the usual weighted-hidden-state/context
aggregation formula. That formula must not be silently assumed to be the
author implementation.

The final class decision is based on softmax attack-class probabilities. The
paper presents a supervised classifier, rather than a VAE reconstruction-error
threshold detector.

### 4. SHAP and deployment

SHAP is post-hoc feature attribution for analyst interpretation. It is separate
from the learned attention weights and is not an additional recurrent block or
the classifier's training target.

SDN's control plane hosts the detection components; alerts/mitigation support
SOC response. These network deployment components are distinct from the
neural classifier. No client model exchange, server aggregation, FL rounds or
personalized FL inference rule is specified. Collaborative learning is described
as future work in the conclusion.

## Exact-reproduction gaps and contradictions

| Detail | Source evidence | Consequence |
| --- | --- | --- |
| Recurrent sequence axis | Section 4.3 says individual packets, no windows; attention formulas sum over sequence positions | The reshape from latent32 to `(timesteps, features)` and the meaning of a timestep are unspecified |
| Cell-state update | Printed Eqs. (8) and (13) show two bracketed terms without an explicit connecting operator | A standard LSTM additive update cannot be claimed to be the literal printed rule |
| Extra hidden-state rule | Eqs. (16)-(17) add gate-weighted interpolation; Table 2 only names LSTM layers | Unclear whether the actual Keras implementation includes these custom operations |
| Activation | Method equations use tanh; Section 4.1/Table 2 say ReLU | A default tanh LSTM and a ReLU-activation Keras LSTM are different implementations |
| Bidirectionality | Section 3.1.2 explicitly describes forward/backward branches; Table 2 lists LSTM64 and LSTM32 | Wrappers, merging operation and effective output widths are unspecified |
| Attention context | Eqs. (18)-(20) give scores/weights, Eq. (21) gives Dense(AWC) | The value representation, weighting/reduction and final dense input shape are unclear |
| VAE loss | Eq. (5) gives a cross-entropy expression; Section 4.1/Table 2 say MSE + KL | Reconstruction-loss target conflicts |
| Classifier loss | Algorithm 1 gives cross-entropy; Section 4.1 says Class-Calibrated Focal Loss; Table 2 lists CC-E | Exact selected loss, calibration and focal parameters are not recoverable |
| Training duration/batch | Algorithm 1 gives epochs50/batch128; Section 4.1/Table 2 give epochs10/batch32 | Two incompatible training configurations |
| Scaling | Algorithm 1 gives min-max; Section 4.3 gives StandardScaler | Different numeric domains, including whether a sigmoid reconstruction output is appropriate for standardized inputs |
| Decoder width | Table 2 gives eight output units; the second dataset has 46 input features | Dataset-specific decoder output configuration is not fully stated |
| Encoder/classifier training coupling | Narrative describes VAE training followed by classifier training | Freeze/fine-tune policy, joint gradients and sampled-versus-mean inference are not explicitly specified |

Conditional mathematical check: if one packet's entire latent vector becomes a
single timestep, the temporal attention softmax has only one entry and equals
one. Taking Eq. (21) literally would then pass a constant attention vector to
Dense. This illustrates why the missing reshape/context rule matters; it does
not prove the authors used that degenerate implementation. Alternatively,
treating latent coordinates as sequence positions would traverse learned
feature coordinates, rather than a history of consecutive CAN packets.

The specification is silent on these necessary tensor-shape and inference
details. No alternatives have been selected or implemented in this review.
Adding the existing 16-frame project window would be an explicit adaptation
to the paper's per-packet pipeline, rather than exact original processing.

## Source-code availability

No GitHub/GitLab/repository URL, code-availability statement or software-release
link was found in the supplied PDF's full text or URI annotations. The paper
states implementation used Python3.8 with Keras/TensorFlow; that identifies the
framework, not an available implementation.

Page 13 states: "Data will be made available on request." This is a data
availability statement, not a promise to release source code.

As of this review, the bounded public searches did not locate a verifiable
author-released implementation of this paper. This is not proof that no public
or private implementation exists. No unrelated EX-LSTM or similarly named
SIoV repository was treated as official code. Direct publisher access was
HTTP403, so supplementary-file absence was not claimed as independently
verified for the entire live publisher site.

The paper's corresponding author is Muddasar Laghari, with listed contact
`muddasar.nizam@outlook.com`. Author code or clarification of input reshape,
recurrent cell, attention context and selected losses would be the most useful
missing evidence. Nobody was contacted.

## Implication for this project

The classifier family to track is EX-LSTM with attention, with a VAE feature
encoder in the paper's full detector. It is not simply a renamed canonical
GRU/MLP backbone. The paper itself is a centralized IDS, not a new FL method.

For later benchmarking, first distinguish an EX-LSTM-only backbone study from
the complete VAE + EX-LSTM detector. Removing the VAE, changing packet inputs
to windows, adding latent128 or choosing a particular attention/loss completion
would need explicit documentation. The current review does not authorize any
such implementation or change to shared benchmark infrastructure.

## Feasibility follow-up: what can actually be reconstructed?

The user subsequently asked whether the publication is sufficient to rebuild
the classifier, given the lack of located author code. This is an assessment,
not authorization to implement it. No model code or notebook was changed.

### Decision under the project's fidelity requirement

An executable VAE + recurrent-attention classifier can be built from the broad
description, with declared completions. An exact reconstruction of the author's
EX-LSTM cannot currently be established from this paper alone. The most serious
gaps determine input semantics, recurrence, attention and the training objective.
They exceed routine choices such as random seeds or file paths.

This distinction is independent of accuracy: a classifier that runs and attains
high scores is not thereby proven to implement the author's method. Similarly,
low scores would not establish a methodological error without checking the
actual selected computation and loss.

### Relative priority of missing evidence

| Priority | Required decision/evidence | Why it matters |
| --- | --- | --- |
| Core | Exact tensor shape entering the first recurrent layer | One step with 32 features, 32 steps with one feature, and a multi-packet sequence have different meanings and computation graphs |
| Core | Recurrence operator and implementation of Eqs. (16)-(17) | A standard LSTM layer does not automatically reproduce the extra hidden-state interpolation; the printed cell update also lacks the usual explicit addition |
| Core | Bidirectional wrappers, merge operation and per-direction widths | A 32-unit unidirectional output and concatenated 32-per-direction output have widths 32 and 64, respectively |
| Core | Attention values/context and actual dense-layer input | Normalized importance weights are not the same tensor as a weighted hidden-state representation |
| Core | Exact supervised loss and calibration/focal parameters | Cross-entropy and focal/calibrated objectives produce different gradients and class-imbalance behavior |
| Important | VAE target, KL weighting/reduction, freeze/fine-tune policy and classifier input | Determines how the feature representation is trained and whether it remains stochastic at prediction time |
| Important | Which normalization and training configuration was actually used | Algorithm 1 conflicts with the implementation section and Table 2 |
| Secondary | Initialization seeds, optimizer defaults and exact dropout placement | Needed for close replication, but do not resolve the core structural omissions |

### Conditional failure cases checked

These are small algebraic probes, not implementation or experimental results.
Evidence: `scratch/laghari_classifier_review/feasibility_probes.json`.

1. **One-timestep temporal attention.** With only one score per packet,
   softmax over time is exactly one. If Eq. (21) is implemented literally as a
   dense layer receiving only that weight, its output is independent of the
   packet. If the author instead weights hidden vectors or uses a different
   sequence axis, that conclusion does not apply. Their actual choice is absent.
2. **Literal multiplicative cell update.** Reading the adjacent bracketed
   terms in Eqs. (8)/(13) as elementwise multiplication, with zero initial cell
   state, leaves that state zero at every timestep. The printed tanh cell-output
   rule then produces zero hidden output. The probe verified this recurrence
   over eight random-gate steps. Replacing the juxtaposition with an addition
   avoids this particular issue, but would be an explicitly declared equation
   interpretation/correction, not a verified author-code operation.
3. **Sigmoid decoder with standardized targets.** Sigmoid reconstruction is
   restricted to (0,1); StandardScaler targets can be negative or above one.
   Such targets cannot be reconstructed exactly by that decoder. MSE still
   runs, so this is not automatically a runtime exception. It is a mismatch
   between the stated output domain and potential target values. Whether the
   author used min-max targets, another decoder or additional scaling is unknown.

The paper's reported performance does not reveal which missing choices were
used and must not be used to select whichever reconstruction scores highest.

### What is routine versus a new model variant?

The stated dense64 encoder/decoder, latent32, recurrent layer sizes64/32,
dropout.3 and class softmax provide useful constraints. They are enough to
specify a model family, but do not fix a unique graph.

A possible implementation hierarchy would give the detailed implementation
section and Table 2 priority for batch size, epochs and layer sizes, then label
unresolved graph/loss choices separately. This is a proposed reconstruction
protocol, not a source-paper requirement or a selected implementation plan.

Using an ordinary BiLSTM, adding conventional attention pooling, choosing
cross-entropy, changing to min-max scaling, or inserting the project's window16
and latent128 would yield a runnable variant. Some choices may be defensible,
but their combination cannot be labeled exact author reproduction without
further evidence. ReLU versus tanh must also be implemented deliberately;
substituting a library's default recurrent activation is not sufficient.

For the current project, the VAE is part of the full proposed detector.
An EX-LSTM-only backbone is a different evaluation target and should be named
as such. FL integration would separately require an explicit policy for VAE
training/sharing and classifier state. The centralized source paper does not
provide those FL rules.

### Recommended evidence to obtain before exact-fidelity claims

The smallest useful author clarification would include the model summary or
model-building function, input reshape, custom recurrent/attention definitions,
loss functions, and VAE training/inference policy. A trained model or architecture
serialization could help establish tensor shapes even without a full training
repository. No author contact was initiated.

If no further evidence becomes available, the honest deliverable is a
paper-guided reconstruction with declared assumptions and separately named
variants. Under the user's requirement that core algorithms match exactly,
the unresolved core items remain evidence gaps; this review does not certify
that a uniquely faithful reconstruction is currently possible.
