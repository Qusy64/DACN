# TFL-CNN paper review and FedMRL confirmation

Date: 2026-10-29 (Asia/Saigon).

## Scope

The user requested confidence clarification for the completed FedMRL notebook,
then explicitly selected the paper "Two-Layer Federated Learning With
Heterogeneous Model Aggregation for 6G Supported Internet of Vehicles" for
read-only analysis. The user will look for the author source. No TFL notebook,
new training experiment, or changes to existing method notebooks are authorized
or performed in this review.

## FedMRL confirmation

The current notebook SHA-256 remains
65ce779721e509c4f25b23881d62d4ce84bba6118da4a2612a48ba1167d7492e,
matching both saved validation sets (71 root and 23 independent shared checks).
The actual notebook fusion, two-CE objective, small-model-only aggregation and
mix-large inference paths were reread. No additional training was run.

The defensible claim is core-method fidelity within the documented IoV
adaptation, not exact reproduction of the image experiments. The private
canonical backbones remain 128-D; the shared auxiliary is a canonical-derived
100-D MLP. Full participation, canonical global-test evaluation and fresh
per-client/round SGD state are explicit decisions. Separate benchmark runs use
one private backbone per fleet and do not demonstrate mixed-architecture fleet
results. Complete qualifications remain in FedMRL_method_and_implementation.md.
No live Kaggle/GPU/full benchmark evidence was added by this confirmation.

## Sources

- Local paper: Paper/Cac_Pp_lienquan/Two-Layer_Federated_Learning_With_Heterogeneous_Model_Aggregation_for_6G_Supported_Internet_of_Vehicles.pdf.
- Xiaokang Zhou, Wei Liang, Jinhua She, Zheng Yan, Kevin I-Kai Wang; IEEE
  Transactions on Vehicular Technology 70(6), 5308-5317, June 2021.
- DOI: https://doi.org/10.1109/TVT.2021.3077893.
- Author institution record (metadata and abstract verified):
  https://research.aalto.fi/en/publications/two-layer-federated-learning-with-heterogeneous-model-aggregation/.

All main-text pages were extracted/read. Complete relevant PDF pages 3-6 were
rendered and visually inspected, including Figures 1-3 and Eqs. (1)-(9).
An independent read-only review agreed on the protocol and missing details.
Evidence is under scratch/two_layer_iov_paper_review/.

## Method

The paper calls its method TFL-CNN. It is horizontal FL with two aggregation
stages across three physical tiers: vehicle, RSU (roadside unit), and cloud.
The two layers refer to aggregation stages, not neural-network depth.

Section III-A (PDF page 4, printed p5311) explicitly states that vehicles share
a unified deep learning model. The feature space/task is common and the samples
differ. Heterogeneity concerns distributed data and vehicle/RSU context; the
paper supplies no incompatible-architecture parameter alignment mechanism.

1. The cloud initializes a common model. Each vehicle trains locally on its own
   labeled images with a CNN/softmax objective, Eqs. (1)-(3).
2. A vehicle sends its local parameters to the supervising RSU. Vehicle locality
   and driving context are also used; raw training images remain local.
3. The RSU combines its J supervised vehicle models using Eq. (4):
   w_RSU_j(t) = (1/J) * sum_i delta_i * w_i(t).
   Eqs. (5)-(7) construct delta from latitude/longitude distance, direction angle
   and velocity. This is the stated formula; do not silently replace /J by a
   sum-of-weights denominator or replace context with sample counts.
4. RSUs send aggregate parameters and context to the cloud. Eq. (8) assigns
   xi_j = (J/n) * log(P(RSU_j)/P(cloud)), using the number of received vehicle
   updates, total network capacity and relative computing power.
5. The cloud forms an updated global model and broadcasts it through RSUs back
   to vehicles. Figure 3 repeats the process until the convergence criterion or
   T iterations. Eqs. (8)-(9) do not fully specify the cloud update (see below).

Prediction uses the trained common global CNN and softmax. There are no
personalized representation projectors, prototype pools or cross-architecture
distillation in this method.

## Reproducibility qualifications

- The specification is silent on this detail: no executable cloud aggregation
  formula applying/normalizing xi_j is given. Eq. (9) states only
  w(t+1) = w(t) + gradient(w); the gradient's computation from RSU models is not
  defined. Figure 3 calls Eq. (9) without filling this gap.
- Eq. (4) divides by J. Its delta weights need not sum to J or one. A normalized
  weighted mean is an engineering proposal unless supported by author code.
- Eq. (7) reuses the RSU index inside a sum whose J counts vehicles. The printed
  distance term grows with distance, despite the prose preference for nearby
  observations. The intended indexing/direction of this effect needs evidence.
- Eq. (8)'s logarithm is negative when RSU computing power is below cloud power.
  No sign handling, normalization or alternative definition is supplied.
- Velocity units/log base/zero-speed handling, concrete CNN widths and depth,
  local optimizer/batch/epoch details, quantitative node-selection thresholds,
  and the convergence threshold are not sufficiently specified for exact code.
- Encryption and secure aggregation are claimed, but no concrete cryptographic
  protocol or formal privacy guarantee is developed in this paper.

These are uncertainties in a paper-only reproduction, not justification to
invent replacement algorithms. The author implementation is needed to resolve
them; any unresolved decisions must remain visible in a future reproduction.

## Experiment context and implications for DACN

Section V uses BelgiumTSC traffic-sign images, expands the dataset tenfold,
partitions it into 500 shards assigned to 25 RSUs, and simulates network latency.
The stated learning rate is 0.005 and maximum iterations 1000. This is not an IDS
experiment or validation on a deployed 6G network. Comparative performance claims
are the paper's reported findings, not independently reproduced evidence here.

The DACN method could be evaluated with separate MLP/CNN/GRU/BERT runs using
one compatible architecture throughout each run, as an explicit architecture
and task adaptation. Its distinctive hierarchy/context weights would still
need to be implemented. The fixed IDS feature specification and Dirichlet index
maps do not provide RSU membership, physical locations/navigation/speed or RSU
hardware power. Such quantities require supplied metadata or explicitly labeled
simulation assumptions; they cannot be inferred from the current windows alone.

## Follow-up: source-code availability in the paper

The user reported being unable to locate the repository and asked whether the
paper mentions code. All ten PDF pages and every URI annotation were checked.
No GitHub/repository URL, code-availability statement, supplementary-code
reference or code-on-request statement was identified. URI annotations point
to author ORCID records, email addresses and cited publications, not code.
This finding concerns the supplied paper and does not prove that no repository
exists elsewhere. The first page identifies Wei Liang as corresponding author
and lists weiliang@csu.edu.cn. No author was contacted.

Evidence: scratch/two_layer_iov_paper_review/code_availability_check.json.

## Follow-up: sufficiency for a paper-based reconstruction

The user asked whether the article alone permits reconstruction after failing
to find author code. Rechecked Eqs. (4)-(9) and Figure 3 with an independent
critique. A runnable reconstruction is feasible with explicit added assumptions.
The absence of public code alone does not prevent a faithful reimplementation;
the substantive obstacle here is the missing cloud-update specification.

The specification is silent on this detail: how the uploaded RSU parameter
states and xi coefficients define the cloud gradient/update in Eq. (9).
Figure 3 line 13 merely calls Eq. (9). A normalized weighted mean, an
unnormalized sum, and a server interpolation/gradient step are distinct added
definitions; the paper does not uniquely select one. Selecting among them
would be a core-method assumption, not an ordinary loader/optimizer default.

The clear hierarchy, common model, local supervision and stated edge formulas
can be implemented. Canonical IoV backbones and benchmark settings are disclosed
context adaptations. RSU membership and physical/hardware context would also
need supplied data or labeled simulation assumptions. Neither runnable code nor
good scores would establish that those assumptions match the authors' code.

The supportable label is a paper-guided TFL-CNN reconstruction with documented
aggregation assumptions. The user's required exact core-method fidelity is not
established by this paper alone. Author clarification/code could resolve the
gap. No implementation was requested or created in this sufficiency review.

## Follow-up: instructor's paper-as-written reconstruction requirement

The user clarified that the instructor requires following whatever the paper
presents and requested unclear parts plus possible handling. This authorizes an
interpretation proposal, not creation or modification of a notebook. The policy
below preserves every executable printed rule and labels unavoidable additions.
It does not assume that poor scores justify improving the algorithm.

### Printed rules that should be retained

- Eq. (4): retain (1/J) * sum_i delta_i*w_i, with J the number of supervised
  vehicles. The /J factor is explicit, even though delta need not sum to J.
  Replacing J with sum(delta) would change the printed method.
- Eq. (5): retain the Euclidean latitude/longitude expression as printed;
  substituting a different geographical distance is an additional adaptation.
- Eqs. (6)-(7): retain the printed driving contribution and distance-proportional
  term. The prose's preference for nearby vehicles does not authorize inverse
  distance weighting.
- Eq. (8): retain (J/n)*log(P_RSU/P_cloud), including its sign. Do not silently
  invert the ratio, take an absolute value, clip signs or introduce softmax.
- Fig. (3): use the coverage/supervision assignment and all listed assigned
  vehicles/RSUs; no top-k or loss-based selection threshold is specified.

### Unclear parts and proposed handling

| Part | Evidence gap | Possible handling and status |
| --- | --- | --- |
| Eq. (7) indices | The sum index is an RSU index, while J is defined as a vehicle count | For fixed RSU j, interpret the denominator as sum_{u in S_j} distance(vehicle_u, RSU_j), where S_j contains supervised vehicles. This is a minimal, disclosed indexing interpretation supported by the definition of J, not a literal transcription |
| Eqs. (8)-(9), Fig. 3 line 13 | No mapping from RSU states/xi coefficients to the cloud gradient/update is given | Use a separately identified completion such as the symmetric parameter aggregation below; this is the main core-method assumption |
| Eq. (3) loss notation | Sample/class indices are inconsistent, including the softmax denominator | Ordinary multiclass softmax cross-entropy follows Eq. (2) and the supervised-learning description. Record that sample/class notation was interpreted accordingly |
| Eqs. (5)-(8) context conventions | Velocity units, angle reference, logarithm base, power measurement and invalid-input handling are unspecified | Declare the base (e.g., natural log), units and context generation/measurement. Require positive velocity and power values, nonzero distance sums and nonempty groups for literal finite formulas; reject invalid contexts rather than silently adding epsilon or uniform weights. Negative coefficients from valid inputs remain valid printed outputs |
| RSU setup | Paper's image experiment uses 25 RSUs but does not define the requested K10/K100 IDS topology | Configure and record M<=K nonempty groups, using a seeded assignment independent of labels/test outcomes. Reuse the same assignment and context across backbone comparisons. Synthetic values are simulation inputs, not measured IDS attributes |
| Local training and model sizes | Exact CNN widths, optimizer, local epochs, batch size and initialization are not fully given | Retain the already authorized canonical backbones and preprocessing. Use paper-stated lr=0.005 where applicable; record every unspecified training choice. Exact original CNN reconstruction is not claimed |
| Stopping, Fig. 3 line 14 | Gradient convergence threshold and norm/criterion are not specified | Use the user's fixed final-round benchmark policy (CIC10/Trust30), explicitly overriding early stopping and original experiment T1000. This is a benchmark adaptation, not a paper-supplied threshold |
| Encryption/secure aggregation | No implementable cryptographic protocol is specified | A numerical single-process FL simulation can evaluate the learning rule, but cannot claim cryptographic/privacy or real network-latency reproduction. A security protocol would be a separate specified implementation choice |

### Candidate cloud completion (proposal, not a paper equation)

Let M be the number of participating RSUs, each with a nonempty assigned group.
A possible completion mirrors the printed Eq. (4) at the cloud tier:

    aggregate(t) = (1/M) * sum_j xi_j(t) * w_RSU_j(t)
    update(t) = aggregate(t) - w_global(t)
    w_global(t+1) = w_global(t) + update(t) = aggregate(t)

This uses Eq. (8), avoids inventing a cloud training dataset or server optimizer,
and supplies an explicit update vector to Eq. (9). However, /M and the definition
of update are both added assumptions. The update vector is not asserted to be a
gradient of a paper-defined cloud loss. This proposal is not uniquely more
faithful than all other possible completions. A sum(xi)-normalized mean or a
weighted-delta server step would be different algorithms and must remain
distinct alternatives. Any such sensitivity runs should be chosen in advance
and reported without selecting a rule from test-set performance.

An independent critique confirmed the printed-rule/interpretation distinction
and found the candidate defensible only as an explicitly named completion.
The accepted author manuscript hosted by Aalto was also checked at Eqs. (4)-(9)
and Fig. (3); it repeats the same cloud-update gap and does not resolve it:
https://acris.aalto.fi/ws/portalfiles/portal/66511678/ELEC_Zhou_etal_Two_layer_Federated_Learning_IEEE_Transactions_on_Vehicular_Technology_2021_acceptedauthormanuscript.pdf.

The reconstruction should therefore carry a paper-to-code mapping identifying
literal equations, notation interpretations, benchmark substitutions and the
cloud completion. No proposed choice was implemented or benchmarked here.

## Selected implementation plan

The user subsequently authorized preparing an implementation plan, selecting
gap resolutions, and documenting the decisions. The selected revision1 rules,
rationale, authoritative context manifests and validation phases are now in
[TFL_CNN_implementation_plan.md](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_implementation_plan.md)
and TFL_CNN_selected_configuration.json. The earlier candidate descriptions above
remain historical reasoning; the selected plan governs future implementation.

The plan retains printed signed trainable-parameter rules, selects the cloud
mean completion, fixes five RSUs for both fleet sizes, and explicitly separates
positive canonical buffer aggregation for the four BatchNorm backbones. It uses
unregularized local SGD at0.005, canonical batching, explicit participation and
failure rules, frozen synthetic context and all48 planned benchmark settings.
33 planning checks and independent reviews passed; no FL training or notebook
implementation was performed. Author clarification could still resolve source-
intent uncertainty, but public code is not a prerequisite for the selected,
explicitly qualified reconstruction.

## Notebook implementation follow-up

The user later authorized notebook coding. The selected reconstruction is now
implemented and locally validated; see
[TFL_CNN_notebook_implementation.md](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_notebook_implementation.md).
The article's omitted rules remain documented assumptions. No actual Kaggle/GPU
or full benchmark completion is inferred from the local synthetic checks.
