---
title: VolleyTactix AI - Automated Volleyball Tactical Intelligence
emoji: 🏐
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Automated Volleyball Tactical Analysis from Broadcast Video

### Native offline desktop edition — Core Preview

Run `START_OFFLINE_PLAYER_APP.bat` (also used by `START_DESKTOP_APP.bat`).
The PySide6 application uses no browser, web server, cloud API or API key.
Choose a local video and team region, preview the player crops, enter a jersey,
verify the selected player, then analyze. HGB is the default team classifier;
the experimental graph is not the production default. Tracking uses bundled
BoT-SORT configuration with ReID disabled. Court regions are uncalibrated.

Player-selection correction: mark **four court corners**, find candidates,
check **4–6 actual teammates including the libero**, then select the target and
confirm their jersey. The app no longer treats the lower screen as a team or
feeds the six highest-confidence humans to HGB. Off-court serving/diving
players can be explicitly reviewed with the off-court candidate option.
Only approved track IDs enter team statistics; a shirt-consistency gate masks
possible cross-team identity swaps. Fewer than four reliably observed teammates
leave HGB unavailable. This does not prove long-term identity correctness.
Preview boxes are shown only on the reviewed first frame; moving playback uses
the analyzed video's actual tracking overlays. Old pipeline-v1 results require
re-analysis before export because their team inputs were not reviewed.

Detector fine-tuning is gated by `fyp/train_player_detector_reviewed.py`.
It requires actual labeled images, all active players on both teams as positive
labels, reviewed referee/bench hard-negative scenes, a source-disjoint
train/val/test split, and a `source_groups.csv` review manifest. It refuses
missing data, unchecked labels, duplicate images across splits, and class-map
drift. Coordinate CSVs and roster selections are not detector-training labels.
No new detector weights were trained for the current correction because that
image-label dataset is missing. Diagnostics and example frames are saved under
`results/player_detection_fix/`.

SQLite, videos and reports are written under
`%LOCALAPPDATA%/VolleyTactixOffline`, outside the installation directory.
Qt exports PDF directly; HTML and CSV are also available. A local font and its
license are bundled. Missing/failed action recognition is **Unavailable/null**,
never a fabricated zero. Fixed-text reports work without an LLM. The optional
local LLM may order predefined facts; rendered numbers and wording remain
deterministic, rather than unrestricted generated claims.

**Release limitation:** this checkout has no jersey OCR ONNX weights,
validated individual-action checkpoint, GGUF language model, or reviewed model
redistribution manifest. Adapters are implemented but these components have
not been tested with real bundled assets. This is a **Core Preview**, not the
complete offline release requested. Clean-PC installation, disconnected-OS
testing and license review remain required before distribution. The Python
network guard complements those tests and does not replace an OS firewall.
CUDA mode is optional and unverified on this CPU-only development machine.

```powershell
python -m pip install -r offline_desktop/requirements.txt
python offline_player_app.py
python -m unittest discover -s offline_desktop/tests -p "test_*.py" -v
python packaging/build_offline.py --edition core
python packaging/build_offline.py --edition full --check-only
```

The one-folder output is `dist/VolleyTactixOfflineCore/`; keep its EXE and
`_internal` directory together. End users of a completed bundle need neither
Python nor separate model downloads. `packaging/VolleyballAI.iss` defines the
Inno Setup installer; compilation requires the developer's Inno Setup tool.
Full-release builds refuse missing model/validation/license assets. Core builds
bundle the existing player detector, ball detector and HGB weights.

Optional asset contracts: `models/jersey_ocr/model.onnx` and `alphabet.txt`
(grayscale 1x1x32x128 CTC, blank index 0, output 1xTxC);
`models/individual_actions.pt`, `action_contract.json` and a validation report
(TorchScript 1x3x16x224x224 RGB [0,1], labels
set/pass/serve/spike/block/dig/unknown, SHA-256-bound `player_rgb_clip_v1`
and validated `consecutive_clip_runs_v1` counting protocol);
`models/llm/report_model.gguf` and a compatible bundled `llama_cpp` runtime.
These integration contracts are not proof of model accuracy.

Native smoke artifacts are under `results/offline_desktop/`.
Official references: [Qt deployment](https://doc.qt.io/qtforpython-6/deployment/deployment-pyinstaller.html),
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python),
[Qwen3-4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF).

### Player analysis application

Run `START_WEBSITE.bat`, then open `http://localhost:8000`. The default interface
is a player-focused workspace with video upload, background processing progress,
a saved match library, player thumbnails, roster identity review, class counts,
timestamped episode playback, coach notes, and per-player HTML/CSV/JSON reports.
Open a downloaded HTML report and use **Print / save as PDF** for a PDF copy.
The previous dashboard and model tools remain available at `/legacy`.

Select **New analysis**, choose a video and analysis length (including full
video), then select a detected near-side player track. Assign a name/jersey only
after reviewing the track in the video. Saved analyses and notes live locally
under `app/data/player_analyses/`; videos and player crops are under
`app/static/outputs/`. Detection and tracking run on the local workstation and
can be slow on CPU. This workspace is a local application, not a hosted Site.

Counts describe **observed participation in predicted team-class episodes**,
not verified individual attacks, defensive actions, touches, points, or faults.
Consecutive same-class predictions merge into one episode. Overlapping windows
are resolved once per frame; missing/occluded and low-confidence player
detections are excluded. Uncovered frames remain unclassified. Tracking IDs,
role suggestions and model probabilities are not independently verified.

Backend checks: `python -m unittest discover -s app/tests -v`.
Browser smoke scripts in `app/tests/qa_player_workspace.py` and
`app/tests/qa_player_upload.py` use Playwright with locally installed Edge and
an owned preview server at port 8767. Screenshots and example reports are saved
under `results/app_workspace_qa/`.

Final Year Project — research-based. Converts raw broadcast match video into a
per-rally tactical coordination report, using detection → tracking → court
projection → identity-stable formation features → a learned sequence classifier.

**Everything in this README is reproducible with one command:**

```bash
python reproduce.py
```

It regenerates every sklearn metric and figure quoted below into
`results/latest/` — the model comparison, the feature ablation, the rule-engine
baseline and the prior-corrected decision rule — records package versions and
SHA-256 hashes of every model file used, asserts the properties the report
claims, and **exits non-zero if any of them fail.** The Mamba checkpoint is
hashed for provenance but not scored (it is a stale comparison-arm artefact;
see §5 / Technical Review S3).

---

## 1. Problem and research gap

Coaching staff need consistent, fast feedback on team coordination. Manual
notation is slow and subjective; existing automated sports analytics focus on
*individual* actions (spike, block, serve) or on ball trajectory, not on
**whole-team spatial coordination**.

The gap this project addresses: classifying a rally window by the *collective*
tactical pattern of six players — how the formation is shaped, how it moves, and
whether it moves together — from a single uncalibrated broadcast camera.

**Four tactical classes**, plus a class-0 noise sink for dead-ball / transition
windows:

| Index | Class | Definition |
|---|---|---|
| 1 | Coordinated Attack | fast approach by front-court attackers with base players held near the net |
| 2 | Coordinated Defense | the team shifts as a rigid unit |
| 3 | Delayed Support | the nearest player reacts late after ball impact |
| 4 | Spacing Breakdown | structural failure — formation too spread or too clustered |
| 0 | Unclassified / Transition | dead ball, too few players, out of play |

---

## 2. Architecture

```
broadcast video (1280x720, 30 fps)
   │
   ├─ PREFLIGHT GATE ─────────── samples the segment, measures the surviving
   │                             player population per stage, ABORTS (exit 2)
   │                             if it is degenerate                fyp/preflight.py
   ▼
DETECTION            dual backend                                  fyp/interfaces.py
   ├─ players: stock YOLOv11 (COCO person) @ imgsz 1280
   └─ ball   : volleyball fine-tune        @ imgsz 1280
   ▼
COURT CALIBRATION    auto court-quad detection, camera-motion            fyp/court.py
                     compensation, binary in/out-of-court mask
   ▼
TRACKING             BoT-SORT / ByteTrack + Kalman tuned for          fyp/tracking.py
                     explosive kinetics; occlusion-bridged slots      fyp/identity.py
   ▼
TEAM SEPARATION      jersey-colour clustering, clusters labelled by       fyp/teams.py
                     median court-side, per-track majority vote
   ▼
FEATURES             18-dim permutation-invariant per-frame           fyp/features.py
                     descriptor (`perm_invariant_v2`)
   ▼
WINDOWING            non-overlapping 29-frame (≈1 s) windows
   ▼
CLASSIFIER           learned — either backend, chosen by file extension
   ├─ scikit-learn (default)                                 fyp/ml_classifier.py
   └─ Mamba SSM / Transformer                                 fyp/mamba_model.py
   ▼
REPORT               per-sequence CSV + annotated MP4 + coordination report
```

Both classifier backends sit behind one `BaseTemporalClassifier` interface and
consume the identical `(29, 18)` tensor, so swapping them is a filename change.

---

## 3. Method — the parts that required a decision

### 3.1 Dual detector

A single detector cannot serve both classes. Measured on this project's own
footage (`results/latest/detector_ablation.csv`):

- **Player** is a canonical COCO object. Stock `yolo11n.pt` returns 14–23
  people/frame on all three source videos. The 416-image Roboflow fine-tune
  collapses to **0.3 players/frame** on unseen footage — max class confidence
  0.06 on a frame containing twelve clearly visible players.
- **Ball** is a ~15 px motion-blurred object. Here the fine-tune wins decisively:
  **67% recall vs stock's 16%** on the same video.

So players come from stock weights and the ball from the fine-tune.

**Inference resolution is not a detail.** A volleyball spans ~15–20 px on a 720p
frame; the Ultralytics default of 640 downscales it to ~9 px, below the smallest
detection stride. Ball recall with *identical weights*: **15% at 640 → 77% at
1280**.

### 3.2 Team separation by jersey colour

The court mask removes coaches, referees and crowd, but still passes **both
teams** — ten players into a six-slot system. No foot-point-vs-net rule can fix
this: at a block, both front rows stand within a metre of each other, on opposite
sides of a line a few pixels wide in a foreshortened view.

Two signals, each used only where it is reliable:

- **Geometry is reliable in aggregate.** Players may not cross the net, so a
  colour cluster's *median* court-side over a warm-up window is a solid team label.
- **Colour is reliable instantaneously**, but has no intrinsic team meaning.

Cluster torso colour → label each cluster by its members' median court-side →
decide membership by colour thereafter, majority-voted per track.
`n_clusters=4` by default because FIVB rules require a contrasting libero
jersey, so a team is *two* colour populations, not one.

Measured: **10.7 → 5.8 players/frame** (team size is 6).

### 3.3 Scale-invariant features

Without a per-camera homography the pipeline uses a **linear** pixel→court
scaling, so "cm" means something different in every video. Absolute features
(`hull_area`, `centroid_x`, `max_pair_dist`) are therefore partly *camera
identity*, and a learner will use them to recognise which video it is looking at.

The invariant block feeds only quantities that survive an unknown scale factor:
dimensionless ratios (compactness, tightest/loosest pair, speed ratio) and the
per-clip z-scored temporal *shape* of every channel.

### 3.4 Evaluation protocol

Two protocols are always reported together:

- **Stratified k-fold** — clips from one video land on both sides. Measures
  *within-video* generalisation. Optimistic.
- **Leave-one-video-out (LOVO)** — every clip of a held-out video is unseen.
  Measures *cross-video* generalisation. This is the honest number.

**The gap between them is a result, not an embarrassment** — it quantifies how
much the model relies on camera-specific cues.

---

## 4. Results

Regenerate with `python reproduce.py`; full tables in `results/latest/METRICS.md`.

### 4.1 Label provenance — the labels are human, and this was verified

The training labels are **human tactical annotations**, not machine-generated.
The chain (`fyp/extract_clips.py`) is:

```
labels.csv  ← HUMAN: (video_file, anchor_time, tactic_class)
   → ffmpeg cuts a 1-second clip at each annotated timestamp
   → clip written into dataset/<tactic_class>/
   → prepare_training_data.py takes the label from that folder name
```

Verified directly: all 159 resolvable `labels.csv` rows land in the folder
their `tactic_class` names — **zero mismatches**.

`fyp/label_clips.py` (a hand-coded rule engine) is a *separate, unused*
labelling path — it never populates those folders and is not in this chain.
So the common objection *"the model just learned your own rules"* does not
apply here, and the rule engine is instead available as an **independent
competing baseline**. See §16 of `Technical_Review_and_QA.md` for the full
verification, including a correction of an earlier version of this README that
stated the opposite.

### 4.2 The baseline ladder

Every predictor sees the identical 29-frame observation window and is scored
against the identical human labels:

| predictor | accuracy | macro-F1 | Cohen κ |
|---|---|---|---|
| majority class (no information) | 0.470 | 0.160 | 0.000 |
| hand-coded rule engine | 0.432 | 0.193 | 0.097 |
| **learned model** (LOVO, cross-video) | **0.484** | **0.299** | **0.161** |

**The learned model beats the hand-coded rule engine by +55% relative macro-F1
and +66% relative κ** — while being scored under the harder cross-video
protocol. That is the quantitative answer to "what does the ML add over your
rules?". The rule engine, for its part, barely clears the majority class
(κ=0.097), abstains on 8% of clips, and *never once* correctly identifies
Delayed Support (recall 0.000).

### 4.3 Feature ablation

| | k-fold macro-F1 | LOVO macro-F1 | LOVO kappa |
|---|---|---|---|
| absolute features | **0.520** | 0.265 | 0.081 |
| scale-invariant features | 0.440 | **0.299** | **0.161** |

Read the *direction*: dimensionless features **lower** the within-video score and
**raise** the cross-video score, nearly doubling kappa. That is the signature of
removing a camera-identity shortcut.

**Formal detector mAP** (§15.1, on the leak-free labelled validation split):
mAP@50 **0.681**, player AP50 **0.819** vs ball AP50 **0.543** — the first
formal metric confirming the player/ball detector split is the right call,
not just the raw detection-count argument in §3.1.

**Two sharper findings from a follow-up audit** (§15.2–15.4, full detail in
`Technical_Review_and_QA.md`):

- **Cross-video ROC-AUC is 0.47–0.54 for every one of the nine candidate
  models — statistically indistinguishable from chance (0.50).** Not "the
  argmax is sometimes wrong" — the predicted probabilities carry almost no
  cross-video ranking information at all.
- **All nine models are flagged overfitting under leave-one-video-out**
  (train-vs-held-out macro-F1 gap 0.71–0.78). Direct measurement of
  inter-video feature drift (`fyp/drift.py`, KS-test + PSI) confirms why:
  mean PSI 0.54–1.51 between every pair of the three source videos — several
  times past the conventional "major shift" threshold of 0.25 — even on
  features specifically engineered to be camera-scale-invariant.

### Honest limitations — state these, do not hide them

1. **Single annotator.** Labels are human tactical annotations (verified — see
   §4.1), but all from one person, so no inter-annotator agreement figure
   exists and the true ceiling for every score below is unknown. Section 6 is
   the protocol for a blind second pass.
2. **Cross-video accuracy (0.484) barely exceeds the majority baseline (0.470),
   and cross-video ROC-AUC is at chance.** The classifier is closer to
   *memorising two videos* than *learning a generalisable tactic classifier* —
   see the overfit-gap and drift findings above. Two of four classes are
   effectively not learned.
3. **16 examples in the smallest class** (Delayed Support), spread over LOVO
   folds, is ~4 per fold. No learner recovers a class from that.
4. **Only 3 source videos** means LOVO trains on 2 of them — not enough for
   any model class evaluated to avoid overfitting to camera-specific cues.
   More *source videos*, not just more clips from the same 3, is the priority.
5. **The current CSVs predate the detector fix** — 3.97 players/frame against the
   5.8 the fixed pipeline now produces. Re-extraction is the first improvement.
6. **Distances are metric only with a homography.** Under the linear fallback
   they are relative, and should be reported as such.

---

## 5. Install and run

> **Training from scratch?** See **[TRAINING.md](TRAINING.md)** — the ordered
> runbook with every command, runtime, and the flag-parity constraint that
> invalidates results if broken.

```bash
python -m venv .venv
```

```bash
pip install -r fyp/requirements.txt
```

Reproduce every metric and figure:

```bash
python reproduce.py
```

Analyse a video end-to-end:

```bash
python fyp/pipeline.py "match.mp4" tactical_ml.joblib --yolo-model yolo11n.pt --ball-model fyp/volleyball_best.pt --imgsz 1280 --team-split colour --tracker botsort --auto-court --court-coords linear --output-video annotated.mp4 --output-csv predictions.csv
```

Train the tactical classifier:

```bash
python fyp/ml_classifier.py training_csv --features invariant --save-model tactical_ml.joblib
```

Re-extract features after a detector change (**flags must match the pipeline**):

```bash
python fyp/prepare_training_data.py "dataset/dataset" --output-dir training_csv_v3 --yolo-model yolo11n.pt --ball-model fyp/volleyball_best.pt --imgsz 1280 --team-split colour --auto-court --court-coords linear --tracker botsort --clean-output
```

One-click runners: `MAKE_DEMO_VIDEO.bat`, `RETRAIN_AFTER_DETECTOR_FIX.bat`.
GPU retraining: `kaggle_retrain_after_detector_fix.ipynb`.

---

## 6. Establishing the performance ceiling (the next step)

The labels are human (§4.1), but they come from a **single annotator**, so the
true ceiling for every score in §4.2 is unknown — no model can be expected to
agree with one person's tactical judgement better than a second qualified
person would.

The protocol that measures it: have a second annotator independently label a
sample of the same clips, blind.

```bash
python fyp/annotate.py dataset/dataset --out gold2_labels.csv --per-class 40
```

```bash
python fyp/ml_classifier.py training_csv --gold gold2_labels.csv
```

`annotate.py` is deliberately **blind** (clips are shuffled across classes and
the existing label is never shown — otherwise the second annotator is anchored
to the first and the agreement becomes self-fulfilling) and **balanced** (equal
clips per class, because proportional sampling would give ~4 Delayed Support
examples).

This reports **annotator-1-vs-annotator-2 κ** — the ceiling — alongside
**model-vs-annotator-2**. If the model's κ approaches inter-annotator κ, the
model is performing as well as the task's own label noise permits, and further
modelling effort is better spent on data collection. **No automated score
should be presented as exceeding the inter-annotator ceiling.**

---

## 7. Repository map

| Path | Role |
|---|---|
| `reproduce.py` | one-command regeneration of every sklearn metric and figure (rule baseline + decision rule included; Mamba hashed only) |
| `TRAINING.md` | ordered training runbook + constraints |
| `run_shards.sh` | parallel feature extraction across all 508 clips |
| `fyp/pipeline.py` | end-to-end video → tactical report |
| `fyp/preflight.py` | pre-run population gate; aborts rather than emit a meaningless report |
| `fyp/interfaces.py` | detector + classifier abstractions, dual detector, backend factory |
| `fyp/features.py` | 18-dim `perm_invariant_v2` contract (single source of truth) |
| `fyp/teams.py` | jersey-colour team separation + per-track voting |
| `fyp/court.py` | homography, auto court detection, camera-motion compensation, mask |
| `fyp/tracking.py`, `fyp/identity.py` | tracker backends; persistent player slots |
| `fyp/ml_classifier.py` | learned tactical classifier, CV protocols, ablations |
| `fyp/annotate.py` | blind human annotation tool for the gold set |
| `fyp/drift.py` | KS-test + PSI inter-video feature drift; live reference-drift scoring |
| `fyp/mamba_model.py`, `fyp/train_mamba.py` | Mamba SSM comparison arm |
| `fyp/analytics.py`, `fyp/roles.py` | measured-vs-literature biomechanics, role inference |
| `fyp/tests/` | 243 tests (1 skipped), most runnable with no GPU |
| `Technical_Review_and_QA.md` | full audit log: every bug, its root cause, its fix |

---

## 8. Testing

```bash
python -m pytest fyp/tests -q
```

243 passed, 1 skipped. The suite encodes the project's own regressions: each
historical failure (§12.8 half-court homography, §12.9 slot starvation, §13.1
detector blindness, §13.7 crowd-captured colour clusters) has a test that
replays the real measured values. Every one of those failures ran to completion
and printed a formatted report — none raised an error. That is why the preflight
gate exists.

---

## 9. References

- Gu, A. & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752
- Zhang, Y. et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022
- Aharon, N. et al. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking.* arXiv:2206.14651
- Ratner, A. et al. (2017). *Snorkel: Rapid Training Data Creation with Weak Supervision.* VLDB 2017
- Jocher, G. et al. *Ultralytics YOLO* (v8, v11). https://docs.ultralytics.com
- Sports-science sources for the biomechanical validation are listed in
  `Technical_Review_and_QA.md` §10.5.

## 10. Experimental spatio-temporal player graph

`fyp/scene_graph.py` provides a lightweight experimental adaptation of the extension in
`app/Volleyball_Graph_Reviewer_Revised.pdf`: complete player graphs, masked
player-ball edges, optional court-reference features, reliable identity links,
two relation-attention layers, separate interaction encoding, two-frame gated
exchange, temporal GRUs, auxiliary classification and visibility-weighted
symmetric KL loss. This is geometric prediction, without a causal claim.

The evaluated prototype is not the PDF's exact reference architecture. Its
interaction stream uses a two-layer edge MLP with masked mean pooling, rather
than two edge-attention layers. Lagged messages are added directly before the
GRUs, rather than separately projected and concatenated as in the manuscript
equations. Court landmarks are summarized as player features, not explicit
landmark/zone nodes. These experiments evaluate this prototype and its available
inputs; they do not establish the performance of the full proposed architecture.

```bash
python fyp/tests/test_scene_graph.py
python fyp/train_scene_graph.py training_csv_v4 --epochs 50
python fyp/report_scene_graph.py results/scene_graph
python fyp/infer_scene_graph.py results/scene_graph/player_graph.pt training_csv_v4/Coordinated_Attack__usa_clip_001.csv
```

Training uses an outer leave-one-source-out split and a separate training-source
validation split to select epochs before refitting on all outer training clips.
The initial CPU experiment uses `--epochs 10 --threads 4 --batch-size 32`; this is a bounded
training run, not a converged long-training experiment.
It compares HGB and majority/random controls on exactly the same outer clips.
`results/scene_graph/` contains pooled metrics, fold confusion matrices,
per-clip probabilities, data hashes and a deployment checkpoint. Exchange
ablations use `--exchange none`, `ir`, or `ri`, with a distinct `--out-dir`.

The available v4 CSV corpus contains 945 clips from eight filename-derived
sources, unlike the PDF's historical 1,094 clips from seven sources. Legacy
coordinates do not verify homography, detection confidence, interpolation
status or player identity. Availability serves as a confidence proxy; metric
edges, court features, identity links and velocities are masked unless callers
supply reliable metadata to `graph_inputs`. These results therefore evaluate
the missing-metadata fallback, not the fully calibrated proposal. More metadata,
annotation audits and the remaining controlled ablations are needed before
claiming that the graph improves the historical baseline.

Inference accepts raw `(T,14)` ball/player coordinates, rather than the existing
18-channel pooled descriptor. `app.model_service.classify_scene_graph` exposes
this separate input contract without replacing the deployed HGB classifier.

### Diagnostic controls

```bash
python fyp/train_scene_graph.py training_csv_v4 --prepare-only --cache results/scene_graph_diagnostics/input_cache.pt --out-dir results/scene_graph_diagnostics --threads 1
python fyp/diagnose_scene_graph.py
python fyp/experiment_scene_graph.py
python fyp/report_scene_graph_diagnostics.py
```

These preserve the original results and use the same 945 clips, source groups,
and inner validation splits. Five fixed controls use width 32 and up to 50
epochs: player-only mean pooling, player-only temporal pooling, two streams
without exchange, bidirectional exchange, and within-clip shuffled frame order.
Source SHA-256 hashes guard cache reuse. Each selection/refit writes epoch-level
JSONL loss, accuracy, macro-F1 and per-class recall. Model selection uses only
inner validation cross-entropy; outer predictions are saved for comparison.
The report verifies that HGB predictions and all clip hashes match the original.
Completed training runs are reused only when settings, implementation,
dependency versions, source hashes and output hashes match. Per-directory locks
prevent duplicate runs from overwriting a running model. A fresh output
directory requests a fresh run. `--selection-metric macro_f1` is available for
future validation-only comparisons; the reported controls retain the original
validation cross-entropy criterion.

Tiny-set overfitting is a separate, training-only diagnostic on 32 balanced
clips, with dropout, ball dropout and KL disabled; its accuracy is not a test
score. Temporal pooling does not introduce unverified identity links. True
identity/camera-motion and improved-calibration experiments require metadata
absent from these CSVs. Comparing the new width-32 models with the original
width-64, ten-epoch model does not isolate a single hyperparameter's effect.

### Follow-up: equivalent input information and repeated seeds

```bash
python fyp/audit_graph_evidence.py
python fyp/graph_available_baselines.py
python fyp/run_scene_graph_multiseed.py
python fyp/report_scene_graph_followup.py
```

The matched-input controls retain the complete current graph tensors after
deterministic within-frame node sorting, including edge features and masks.
They retain frame order and add no coordinates, recovered identities or motion
estimates. They reject nonzero identity links because canonicalizing verified
temporal identities would require an additional relabeling contract. The small
MLP has 16 hidden units. The paired HGB controls use the same fixed 100-iteration,
15-leaf, 32-bin settings on graph inputs and engineered 132-D inputs; these are
separate from the original HGB reference. Column filtering/scaling use only the
relevant training groups. Input dimensions and parameter counts are recorded;
the architectures are not parameter-matched.

No-exchange and bidirectional graph comparisons retain width 32, the same
optimization and source splits, and a 50-epoch maximum across seeds 7, 42 and
123. The existing verified seed-42 results are reused. Reported standard
deviations describe random-seed variation, not confidence intervals or new
independent matches. Per-fold recall and learning curves accompany pooled
results in `results/scene_graph_followup/`.

The evidence manifest aligns all 945 filenames and labels with the annotation
rows and records potential source times. Static court labels and the one-source
render cache are candidates for reconstruction, not verified per-clip geometry
or identity evidence. The fully reliable-metadata versus masked-metadata graph
experiment remains pending source footage and validation of those records.
The follow-up reporter also creates an include-ready LaTeX discussion supplement
at `app/graph_evaluation_discussion.tex`, keeping the historical paper separate.
# Encoder investigation after the information-matched controls

The legacy graph and the full PDF proposal remain distinct. The separate
`fyp/graph_encoder_study.py` pilot tests the encoder without making exchange
more complex. It adds train-only, masked channel normalization and optional
global geometry ratios (player spacing, formation spread and relative ball
position). These use uncalibrated source coordinates and a clip-derived scale;
they are not verified court measurements, physical identities or velocities.

```powershell
python fyp/audit_graph_encoder.py
python fyp/run_graph_encoder_study.py --epochs 50 --workers 4
python fyp/report_graph_encoder_study.py
python -m unittest discover -s fyp/tests -p "test*graph*.py" -v
```

Use an environment with the project dependencies (Python 3.11 on the current
workstation). Results are written under `results/scene_graph_encoder/`:

- `real_clip_trace.npz`, `trace_metadata.json` and `sensitivity.csv`: raw input,
  edge messages, pooled/temporal features and final prediction for a real clip.
  The legacy all-data checkpoint is used only for diagnostic sensitivity.
- `real_clip_graph_frames.png`: actual CSV coordinate schematics, not video
  frames; `real_clip_trace.png`: processing-stage heatmaps.
- `fold_class_concentration.csv`, `fold_details.json`, confusion matrices and
  learning curves: all 48 existing graph/seed/source folds.
- `study/`: four matched graph variants (mean without geometry, mean with
  geometry, attention with geometry, mean-plus-max with geometry) and two MLP
  controls using the same standardized graph channels. Each graph fold saves
  an encoder trained without that held-out source, enabling leakage-free HGB
  probes of its spatial and final embeddings.
- `encoder_report.txt`, `encoder_comparison.png`, `encoder_fold_metrics.csv`
  and `verification.json`: recomputed results and checkpoint verification.

This is a seed-42 exploratory pilot over the same 945 clips and eight
filename-derived source groups. Venue/team independence remains unaudited.
Pooling variants share width, allocated parameter count, initialization and
training settings, though attention queries are inactive in the other pools.
The common projected pool changes the mean baseline relative to the legacy
prototype. Ball dropout is zero in all pilot variants to avoid leaving ball
information in geometry when PB edges are dropped. Inner validation selects
epochs by log-loss; outer held-out sources are never used to fit normalizers,
encoders or probe classifiers. No improved encoder is selected for deployment
using these outer scores. A multi-seed exchange claim requires a subsequent
controlled study with encoder selection performed inside training groups.

`app/graph_encoder_study_discussion.tex` is an include-ready pilot supplement;
the original manuscript PDF is not rewritten by these scripts.

```powershell
python fyp/infer_graph_encoder_study.py results/scene_graph_encoder/study/mean_geometry/fold_0.pt training_csv_v4/Coordinated_Attack__usa_clip_001.csv
python fyp/render_graph_encoder_study.py
python fyp/audit_new_graph_encoder.py
```

The renderer reuses the short real sample's cached detections and writes a
four-frame contact sheet and slow-motion MP4 under
`results/scene_graph_encoder/visual_output/`. It uses the predetermined
mean-plus-geometry fold-0 encoder as an unlabelled demonstration. Displayed
probabilities are uncalibrated model outputs, not accuracy measurements.
