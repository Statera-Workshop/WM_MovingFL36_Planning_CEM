# WM_MovingFL36_Planning_CEM

**Phase 2 item `World_Model_Based_Planning` - S-verification (works + converges on simple data) on Moving-FL36 (synthetic glyph video)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| World_Model_Based_Planning | M07 planning.path_motion_planning | none (planning with a learned model) | inference only | pass | 0.302 mean over 9 seeds (range 0.200 - 0.400) |

## Method

Model-predictive control with the cross-entropy method inside the trained action-conditioned world model (horizon 6, 64 samples, 4 iterations) moves the agent glyph to a goal image; references: random actions and the same planner with an identity model.

Paper: CEM planning in learned models as in PlaNet (Hafner et al. 2019, arXiv:1811.04551)

## Results (Moving-FL36 (FL36 object crops moving on a 64 x 64 canvas, 10 frames; 256 test sequences))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| wm_plan | 777 | pass | goal_success | 0.400 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s778 | 778 | pass | goal_success | 0.320 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s779 | 779 | pass | goal_success | 0.200 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s780 | 780 | pass | goal_success | 0.300 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s781 | 781 | fail(below_min) | goal_success | 0.120 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s782 | 782 | fail(below_min) | goal_success | 0.160 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s783 | 783 | pass | goal_success | 0.260 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s784 | 784 | pass | goal_success | 0.300 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s785 | 785 | pass | goal_success | 0.340 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s786 | 786 | fail(below_min) | goal_success | 0.180 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s787 | 787 | pass | goal_success | 0.320 | - -> - | 0.01 | success_random=0.020, success_identity_model=0.000, peak_vram_gb=0.060 |
| wm_plan_s788 | 788 | pass | goal_success | 0.280 | - -> - | 0.01 | success_random=0.000, success_identity_model=0.000, peak_vram_gb=0.060 |

## Known failures - challengers welcome

These runs of this repository did not pass the S rule. They are kept as they are: no tuning was done after the failure. The mean in the Status table uses the passing runs only, so read it together with this table. The verdict, the reason and the full logs (`results/<run>/result.json`, `loss.jsonl`) are published so that the failure can be checked.

| run | seed | S verdict | reason / value |
|---|---|---|---|
| wm_plan_s781 | 781 | fail(below_min) | 0.12 < 0.2 |
| wm_plan_s782 | 782 | fail(below_min) | 0.16 < 0.2 |
| wm_plan_s786 | 786 | fail(below_min) | 0.18 < 0.2 |

**Looking for challengers.** If you can make this method converge or pass on the same data and budget - a fix, a better setting, a bug report in `code/` - please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files. The S rule above is the bar; a run that meets it will be added to this table with credit.

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No weights of its own: the planner uses the world model of [WM_MovingFL36_ActionCond_ACWM](https://github.com/Statera-Workshop/WM_MovingFL36_ActionCond_ACWM).

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python wm_plan.py --name wm_plan
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
