# Reproducing the NeurIPS 2026 evaluations

There are two ways to get the paper's evaluation numbers:

- **From the archived paper runs (this repo).** Rebuilds the published values for every
  model, from the results trees and generations the paper used.
- **From scratch, with the public release** ([`solaris-wm/solaris`](https://github.com/solaris-wm/solaris)).
  Regenerates the videos and re-scores them. Only the Solaris weights are released, so this
  covers the Solaris and ground-truth rows, not the ablations.

[`NEURIPS2026_PROVENANCE.md`](NEURIPS2026_PROVENANCE.md) records where each published number
came from (code state, results tree, logs) and the known discrepancies.

## What lives where

| Place | What it holds for the paper's evals |
|---|---|
| [`solaris-wm/solaris`](https://github.com/solaris-wm/solaris) (public, branch `v2`; camera-ready eval in PR #7) | Model code; the generation configs (`config/inference.yaml` for the eval sets, `config/inference_fvd.yaml` for FVD); eval segment ids (`src/data/eval_ids/`); FID during inference; the maintained copies of `vlm_eval/` and `fvd/` |
| This repo (`neurips2026-camera-ready`) | Development history of the eval code; every results tree behind the paper; the table builders; the FVD archive; the human evaluation; scripts for figures made outside the eval pipeline; provenance |
| [`ojmichel/jax_oasis`](https://github.com/ojmichel/jax_oasis/tree/neurips2026-camera-ready) (private, `neurips2026-camera-ready`) | Training, and the generation runs and in-training FID behind every paper row (`NEURIPS2026.md`) |
| [`nyu-visionx/solaris-eval-datasets`](https://huggingface.co/datasets/nyu-visionx/solaris-eval-datasets) | Ground-truth eval episodes. These are the episodes the paper scored: spot checks of action files from Movement, Building, Grounding and both Consistency sets are byte-identical to `mc_multiplayer_v2_eval_new_sneak_combined/` (checked 2026-12-09). The Hugging Face `oneLooksAwayEval` is the paper's `oneLooksAwayEval_long`. |
| `gs://solaris-central1/solaris/data/neurips_eval_coMovement/coMovementAlwaysRelativeMotionEval` (team-only bucket) | Co-Movement ground truth (published as `coMovementEval`); not on Hugging Face yet |
| [`nyu-visionx/solaris`](https://huggingface.co/nyu-visionx/solaris) | Released weights: `solaris.pt` and its training stages. The ablation checkpoints are not released. |

## From the archived paper runs (this repo)

Run from the repository root. The archived generations and features are in team-only GCS
buckets and on the lab's disks (paths in the provenance doc). Re-scoring with the VLM judge (`gemini-3-flash-preview`, a
preview model) can move individual cells by a few points; see the Movement re-run in the
provenance doc.

| Paper result | Command | Notes |
|---|---|---|
| Tables 2 and 3: VLM accuracy and FID | `python vlm_eval/build_vlm_tables.py --late-tree results_json_late_episode_strict` | Reads the paper's trial files; `--late-tree` is required. The FID cells come from jax_oasis's in-training eval and are written into the script (sources traced in the provenance doc). |
| Co-Movement column | `bash vlm_eval/comovement_rel_models.sh` | Downloads each model's 32 co-movement generations from GCS and scores them; see `vlm_eval/COMOVEMENT_EVAL.md` |
| Table 8: test-split FVD | `bash fvd/fvd_table8.sh` | From the archived I3D features; see `fvd/README.md` |
| App. D.1: human evaluation | `python3 human-eval/score_human_eval.py` (per annotator) and `python3 human-eval/pool_human_eval.py` (pooled) | Scores the committed annotations; `human-eval/RESULTS.md` records which annotation snapshot the paper used |
| Fig. 9 and the App. B mouse-action histogram | see [`figures/README.md`](../figures/README.md) | |
| Fig. 14: VLM query figure | Figma; see [`figures/query_figure/README.md`](../figures/query_figure/README.md) | |

## From scratch with the public release

In a checkout of `solaris-wm/solaris` that includes PR #7, set up as its README describes:

```bash
hf download nyu-visionx/solaris --local-dir ./pretrained
hf download nyu-visionx/solaris-eval-datasets --local-dir ./datasets --repo-type dataset
# Co-Movement ground truth, until it is on Hugging Face (team-only bucket):
mkdir -p ./datasets/eval/coMovementEval
gsutil -m cp -r gs://solaris-central1/solaris/data/neurips_eval_coMovement/coMovementAlwaysRelativeMotionEval/test \
    ./datasets/eval/coMovementEval/
```

1. **Generate the eval videos** (32 episodes per eval set). FID is printed in the log:

   ```bash
   CUDA_VISIBLE_DEVICES=0 python src/inference.py experiment_name=solaris device.eval_num_samples=32
   ```

2. **VLM accuracy**, with the paper's protocol (judge, thinking per task, late-episode query, 3 trials):

   ```bash
   export GEMINI_API_KEY=...
   cd vlm_eval && python run_all_evals.py --num-trials 3
   ```

3. **FVD** on the 2,048 test-split segments. This needs the `duet` training dataset
   (`hf download nyu-visionx/solaris-training-dataset`, then `unshard_dataset.py`, as in the
   solaris README):

   ```bash
   python src/inference.py --config-name inference_fvd experiment_name=solaris
   bash fvd/run_fvd.sh output/solaris/duet_2048
   ```

The paper's numbers were produced by jax_oasis on TPU (generation and in-training FID), so
the public route should land close to them but not reproduce them exactly.
