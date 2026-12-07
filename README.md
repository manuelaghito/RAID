# RAID



## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!

## Add your files

* [Create](https://docs.gitlab.com/user/project/repository/web_editor/#create-a-file) or [upload](https://docs.gitlab.com/user/project/repository/web_editor/#upload-a-file) files
* [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin https://git.imr.no/ocenography/raid.git
git branch -M main
git push -uf origin main
```

## Integrate with your tools

* [Set up project integrations](https://git.imr.no/ocenography/raid/-/settings/integrations)

## Collaborate with your team

* [Invite team members and collaborators](https://docs.gitlab.com/user/project/members/)
* [Create a new merge request](https://docs.gitlab.com/user/project/merge_requests/creating_merge_requests/)
* [Automatically close issues from merge requests](https://docs.gitlab.com/user/project/issues/managing_issues/#closing-issues-automatically)
* [Enable merge request approvals](https://docs.gitlab.com/user/project/merge_requests/approvals/)
* [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

* [Get started with GitLab CI/CD](https://docs.gitlab.com/ci/quick_start/)
* [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/user/application_security/sast/)
* [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/topics/autodevops/requirements/)
* [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/user/clusters/agent/)
* [Set up protected environments](https://docs.gitlab.com/ci/environments/protected_environments/)

***
# Data

## Processed data (data/processed/)

- 800m_on_160m_grid/, 160m/: daily surface fields, one file per day and variable (YYYYMMDD_<var>.npy),
  var = temp, salt, u, v (u/v moved onto the rho points)
- Units: °C, psu, m/s, NOT normalized
- 800m files: reprojected to the 160m grid, cropped to the
  NorFjords extent, interpolated (<method>) to 160m resolution
- Land cells: <NaN / fill value>; land mask in <file>, 1 = sea, 0 = land

## Other NorFjords regions (data/processed_<region>/)
- A04 is `data/processed/` (`configs/base.yaml`); every other region has `configs/base_<region>.yaml`
  (A01..A13) with its own 160m path, `reference_file` (grid, static fields) and `processed_dir`
- each region has its own 160m grid and projection offsets, read from the file's `grid_mapping`;
  the regions overlap (e.g. about half of A03's sea cells lie inside A04)
- `scripts/preprocess.py --years` splits the work per year; `scripts/preprocess_regions.sh` runs many
  regions and years side by side in a screen session (4 threads per job)
- each run appends its command, git commit, method and paths to `<processed_dir>/preprocess_provenance.txt`
- `data/processed/800m_on_160m_grid/*_salt.npy` were remade with cubic interpolation (2026-11-20); the
  earlier linear ones are in `data/processed/archive_salt_linear_20261021/`

## Normalization
- mean/std stored in <file>.npz (keys: <mean, std>)
- computed from sea cells in the training period only
- applied in Dataset at load time; model outputs are converted
  back to °C before computing metrics

## Train/val/test split
- by year, defined under `split` in the step1 configs
- `split.test`: held-out years, never used in training/CV
- `split.folds`: train/val years per CV fold, picked with `--fold` (required by train.py)

## Edge trimming
- `train.edge_pixels: N` in the step1 configs (default 0 = no trimming; CLI `--train_edge_pixels`)
- drops a frame of N cells along each grid edge from the **training** loss,
  to keep the 160m model's open-boundary zone from driving training
- loss mask only: inputs keep the edge cells (model still sees them as context),
  and normalization stats still use all sea cells
- with random patches, crops overlapping the frame just have fewer loss cells
  (masked_mse averages over the remaining sea cells)
- the validation loss that picks `best.pt` uses `train.val_edge_pixels` (default 0) instead,
  so runs with different `edge_pixels` select their checkpoint on the same cells
- evaluation scores all sea cells by default; `evaluate.py --edge_pixels N` scores the interior only
  (written to `eval_<split>_trim<N>/`), so runs trained with different `edge_pixels` compare on the same cells
- implemented by `trim_edges()` in `src/raid/data/dataset.py`

## Comparing runs
- `train.seed` (CLI `--seed`) fixes model init, crop positions and batch order; the spread between seeds
  is about as large as the effects tested so far, so compare settings over several seeds
- keep `train.epochs` identical: the cosine LR schedule is stretched over it, so it changes every epoch's LR
- train.py writes the resolved config to `<run>/config.yaml` and the settings to the top of `train.log`
- `--fold full` has no validation and keeps the last epoch; prefer the fold ensemble (`--fold ensemble`)
- results table over many runs, pooling runs that differ only in `_seed<N>`:
  `python3 scripts/summarize_runs.py <folder with runs> --eval eval_test_trim10`

## Diagnostics (CPU, from what evaluate.py saved)
- `scripts/consistency_stats.py`: splits the baseline (and model) error into a large-scale part, where 800m
  and 160m disagree at scales both resolve, and a small-scale part (sub-800m detail)
- `scripts/smallscale_stats.py`: does the model reproduce the 160m target's gradients and small-scale
  variance, and how are they tied to the bathymetry slope (RMSE alone rewards smooth fields)
- usage lines at the top of each script

## Metrics
- RMSE etc. over sea cells only, in physical units (°C, psu, m/s)
- baseline = interpolated 800m vs 160m

## Several target variables in one model (e.g. u and v)
- `data.target_vars: [u, v]` with `data.input_vars` starting with the same variables
  (`configs/step1b_unet_uv.yaml`): one model output per target variable, each a correction to the
  interpolated input of that variable
- the loss is the masked MSE over all outputs; each variable is normalized, so they weigh equally
- the run folder is named after all targets (`<output_dir>/u_v/<fold>`); evaluate.py writes one subfolder
  per variable (`eval_test/u/`, `eval_test/v/`), and summarize_runs.py shows one row per variable (`[u]`, `[v]`)

## Training on several regions
- `data.processed_dir` may be a list of regions (`configs/step1b_unet_uv_regions.yaml`: A04, A03, A05);
  training draws `train.crops_per_day` crops per day from every region, with the same year split in each,
  so the test years stay out everywhere
- normalization stats (also for the static fields) are pooled over all regions' training years and saved
  in `norm_stats.npz`; validation (picks `best.pt`) and evaluation use the first region
- `evaluate.py --processed_dir data/processed_A05` scores a model on another region's data, with the
  normalization of its training regions; results go to `eval_<split>[_trim<N>]_processed_A05/`

## Names used in results and figures
| name | tag | in code / run folders |
|---|---|---|
| plain | `plain` | target `160m`, no loss mask (`configs/step1b_unet_uv.yaml`; earlier "a04", "m160", "normal") |
| detail target | `detail` | `data.target_dir: 160m_adj` (`target_adj`, runs `20261126_plain_target_details/detail_seed<s>`) |
| agreement-weighted loss | `agreeweight` | `loss_mask: loss_mask_uv_weight` (earlier "mask B soft", runs `agreeweight_seed<s>`) |
| agreement-masked loss | `agreemask` | `loss_mask: loss_mask_uv_daily` (earlier "mask B hard", runs `agreemask_seed<s>`) |
| fjord-only loss | `fjordonly` | `loss_mask: loss_mask_uv_fixed` (earlier "mask A"; dominated by agreeweight) |
| fjord cells | `fjordcells` | the `loss_mask_uv_fixed/static.npy` map used as an evaluation region |
| + land flag | `+landflag` | static inputs `land_800m`, `dist_800m` (branch `land800`) |

Figure files carry `__<tag>-s<seed>-<fold or ens>` per model, e.g. `fjord_examples_speed__plain-s2-val2024_detail-s2-val2024.png`.

## Detail target: training on the predictable part only (`target_adj`)
- NorKyst and NorFjords are separate simulations: their eddies drift apart, and that large-scale mismatch
  (about 85 % of the interpolation error) cannot be predicted from the 800m input
- `scripts/make_target_adj.py` writes `<processed_dir>/160m_adj/`: target − (L − L̄), with L = S(target) − S(input)
  the day's large-scale mismatch (S = smoothing over sea, σ = 1.6 km) and L̄ its per-cell mean over the training
  years (the systematic, predictable part, kept)
- the detail target is the 160 m field with its large scales replaced by NorKyst's (+ L̄)
- train with `data.target_dir: 160m_adj` (`configs/step1b_unet_uv_adj.yaml`); `evaluate.py --target_dir 160m`
  scores against the real target as well (`eval_<split>..._target160m/`)


## Training only where the input can explain the target (loss masks)

`data.loss_mask: <folder>` (under each processed_dir) restricts the training **and** validation loss:
`<folder>/static.npy` is one 0/1 mask for every day, `<folder>/YYYYMMDD_mask.npy` one per day; either may hold
weights in 0..1 (the loss is the weighted mean). Inputs are unchanged and the model still predicts everywhere.
`scripts/make_loss_masks.py` writes three for u+v (vector), with L the day's large-scale mismatch, L̄ its
2023-2025 mean and s the small-scale difference:

| name | folder | config | keeps |
|---|---|---|---|
| fjord-only | `loss_mask_uv_fixed` | `step1b_unet_uv_maskfixed.yaml` | cells where mean s² ≥ mean (L−L̄)²: fjords, sounds (17 % of A04) |
| agreement-masked | `loss_mask_uv_daily` | `step1b_unet_uv_maskdaily.yaml` | cell-days where (L−L̄)² ≤ S(s²) that day (~21 %) |
| agreement-weighted | `loss_mask_uv_weight` | `step1b_unet_uv_maskweight.yaml` | weight S(s²) / (S(s²) + (L−L̄)²) per cell-day |

`scripts/score_masked.py` scores saved predictions (CPU) on any of these masks, e.g. only in the fjords:

```bash
python3 scripts/score_masked.py --processed_dir /data/prosjekt/15915_RAID/data/processed --edge_pixels 10 \
    --masks all loss_mask_uv_fixed --eval_dirs plain=<run>/u_v/ensemble/eval_test_trim10 detail=<run2>/u_v/ensemble/eval_test_trim10_target160m
```

## One model for the 13 regions
- day-of-month validation: a fold with `val_days_of_month: [1, 2, 3, 4, 5]` and `gap_days: 1` (fold `dayval` in
  `configs/step1b_unet_uv_maskweight_13reg*.yaml`) validates on those days of every month in every region;
  training drops them and 1 day on each side. The test year stays out
- `data.val_processed_dir`: regions used only for validation instead (`configs/step1b_unet_uv_maskweight_valregion.yaml`)
- climatology inputs: `scripts/make_climatology.py` writes six maps per region (`static/clim_*.npy`: mean 160m u, v
  and speed, speed std, mean correction to the 800m input) from the fold's training days only; list them in
  `data.static_inputs` (`configs/step1b_unet_uv_maskweight_13reg_crops12_clim.yaml`)
- fine-tuning on one region: `--init_from <run>` starts from that run's `best.pt` and keeps its normalization:

```bash
python3 scripts/train.py --config <config of the parent run> --fold dayval --init_from <parent run> \
    --processed_dir /data/prosjekt/15915_RAID/data/processed_A05 --lr 1e-4 --epochs 6 --crops_per_day 20 --output_dir <new folder>
```

## Run tools
- `scripts/seed_study.sh`: train (folds val2024 + val2025) and evaluate one config for several seeds
  (`LABEL`, `SEEDS`, `EPOCHS`); `scripts/queues/`: the run queues as launched, by date
- `scripts/eval_to_netcdf.py`: netCDF of an evaluation for ncview/Panoply, day by day target, baseline,
  model, errors and monthly RMSE maps, on the region that was scored (`--nk800` adds the raw 800m field)


***
# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thanks to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
