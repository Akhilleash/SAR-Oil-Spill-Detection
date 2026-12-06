# Colab GPU worker: setup and operation

How it works and why: [automation_design.md](automation_design.md).
Never paste a token into a notebook cell, an issue, a commit or a chat.

## One-time setup

### 1. GitHub labels

From a local clone, with the GitHub CLI signed in:

```powershell
uv run python scripts/setup_labels.py --repo Akhilleash/SAR-Oil-Spill-Detection
```

This creates `job`, `pending-approval`, `queued`, `running`, `succeeded` and `failed`.

### 2. A fine-grained token for the worker

GitHub → *Settings → Developer settings → Personal access tokens → Fine-grained
tokens → Generate new token*:

| Setting | Value |
|---|---|
| Token name | `oilspill-colab-worker` |
| Expiration | 30–90 days (renew when it expires) |
| Resource owner | `Akhilleash` |
| Repository access | **Only select repositories** → `SAR-Oil-Spill-Detection` |
| Repository permissions → **Issues** | **Read and write** (read jobs, labels, comments) |
| Repository permissions → **Contents** | **Read-only** (fetch commits; compare commit with `main`) |
| Repository permissions → **Metadata** | Read-only (required, set automatically) |
| Everything else | No access |

The token cannot push code, change settings, merge pull requests or read other
repositories. Copy it once; GitHub will not show it again.

### 3. Colab Secret

Open `notebooks/colab_worker.ipynb` in Colab (*File → Open notebook → GitHub*,
repo `Akhilleash/SAR-Oil-Spill-Detection`). Then:

1. Click the key icon (**Secrets**) in the left sidebar → *Add new secret*.
2. Name it `GITHUB_TOKEN`, paste the token as the value, and turn on **Notebook access**.

Colab stores secrets per Google account. They are not saved in the notebook
file. The notebook hands the token to the worker on stdin; it never appears in
an environment variable, a command line, a file or the cell output.

### 4. Google Drive folders

The notebook creates these on first run, under *My Drive*:

```
oilspill/
  datasets/      put each dataset in its own folder: datasets/dartis/, datasets/m4d/
  runs/          one folder per job (written by the worker)
  worker/        create a STOP file here to stop the worker
```

Upload datasets unchanged (original format) into `datasets/<id>/`. Allowed IDs
are listed in `configs/worker/worker.yaml` (`dartis`, `m4d`).

## Running the worker

1. In Colab, choose *Runtime → Change runtime type → GPU (e.g. T4)*, then connect.
   If Colab warns that the notebook was not authored by Google, choose *Run anyway*.
2. Run the cells in order. *Runtime → Run all* works too, but note that it
   also **starts the worker** (step 8). To check the setup without starting
   the worker, run steps 1–7 one at a time. Each step stops with an
   explanation if something is wrong:
   - **No GPU** (step 2): the runtime type isn't a GPU.
   - **Drive** (step 3): a Google pop-up asks for permission to access your
     Drive. Approve it with the account that should hold `oilspill/`;
     *Run all* waits until you do.
   - **Missing secret** (step 4): `GITHUB_TOKEN` isn't set or doesn't have
     notebook access. Colab may also ask you to grant the notebook access.
   - **Clone failed** (step 5): the token is wrong, expired or lacks Contents
     read access.
   - **CUDA unusable** (step 7): the self-test failed; its reason is printed
     above the error.
3. Step 2 prints `nvidia-smi` and the driver's maximum CUDA version. Step 7
   prints the chosen PyTorch build (`cu130` or `cu126`), the install, then the
   self-test: Python, torch and CUDA versions, cuDNN, `CUDA usable`, the GPU
   and a matrix-multiplication smoke test (`matmul sum = 1073741824`).
   The first run of step 7 downloads several GB (5–10 minutes).
4. Step 8 runs the worker. It prints the GPU, the PyTorch build and
   `worker … polling <repo> as <your login>` (GitHub sign-in worked), then
   stays quiet until a job arrives. Keep the browser tab open. Colab ends
   idle sessions and caps total session time, depending on your plan.

**Stopping the worker:**
- **Graceful:** create an empty file `oilspill/worker/STOP` in Drive. The worker
  stops after the current job.
- **Immediate:** press stop on cell 8. A running job stays `running` and is
  recovered automatically after 30 minutes.
- **Idle:** the worker stops by itself after `MAX_IDLE_MINUTES` (60) with no jobs.

## Submitting and approving jobs

From a local clone (or ask Claude Code):

```powershell
uv run python scripts/submit_job.py --type inspect_dataset --dataset dartis --config configs/inspect/dartis.yaml
```

The script:
- uses the current tip of `origin/main` as the job's commit (or `--commit <sha>`);
- checks that the commit is on `main` and that the config file exists there;
- opens an issue labelled `job` and `pending-approval`.

**To approve**, open the issue, check the spec block (job type, commit, config
and dataset), then remove `pending-approval` and add `queued`. Or:

```powershell
gh issue edit <number> --repo Akhilleash/SAR-Oil-Spill-Detection --remove-label pending-approval --add-label queued
```

Only accounts listed under `approvers` in `configs/worker/worker.yaml` count
as approvers. The worker checks that:
- the **latest** `queued` label was added by an approver;
- that happened after the last edit of the issue text (editing an approved
  issue revokes the approval: re-approve by removing and re-adding `queued`);
- the issue was `pending-approval` first. An issue created with `queued`
  already set is rejected.

If anyone else adds `queued`, the job is rejected (`failed`), not run.

## Inspecting results

```powershell
uv run python scripts/job_status.py --state all
```

- **On GitHub:** the issue shows the claim, a live status comment with the
  last heartbeat, and the result. A success shows a metrics table; a failure
  shows the exit code and the last 40 log lines, with secrets redacted.
- **On Drive:** results are under `oilspill/runs/<job_id>/`:
  - `attempts/<n>/logs/job.log`: the full log;
  - `attempts/<n>/outputs/`: outputs (for example `inspection.md`);
  - `attempts/<n>/metrics.json` and `run_info.json`: metrics, and the
    Python, torch and GPU versions used;
  - `checkpoints/`: training checkpoints, shared across attempts;
  - `DONE.json`: the final state.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Job type not implemented yet (`train`, `evaluate`, `predict` in this phase) |
| 3 | Bad input: missing dataset folder, unreadable config, setup or checkout failure |
| -1002 | Timed out (`max_runtime_hours`) |

## When Colab disconnects

- The job's issue stays `running`, and heartbeats stop.
- When a worker runs again (yours, after reconnecting) and sees no heartbeat for
  30 minutes, it re-queues the job as attempt `n+1`. With `resume: auto` the
  job continues from its newest checkpoint in `runs/<job_id>/checkpoints/`.
- After 3 attempts the job is marked `failed`. Submit a new job to retry.
- If no worker is running, queued jobs just wait.

## Current limitations

- `train`, `evaluate` and `predict` are placeholders until model code exists.
- Validated on one Colab GPU type (see below). Real jobs have only been
  `inspect_dataset` runs so far (see the validation record); training jobs and
  recovery after a disconnect haven't been tested on Colab yet.
- Run one worker at a time. Duplicate protection is strong but not strictly
  guaranteed on Google Drive.
- See *Known limitations* in the design document for the security assumptions.

## Validation record

**2026-12-06, first real Colab GPU run** (notebook at `main` `30801c8`;
steps 1–7, then step 8 started and interrupted with no jobs queued):

| Item | Result |
|---|---|
| GPU | Tesla T4, 15360 MiB, compute capability 7.5 |
| NVIDIA driver / max CUDA | 580.82.07 / 13.0 |
| PyTorch extra chosen | `cu130` (by step 7 and by the worker) |
| Python (job environment) | 3.12.3 (the runtime's system Python 3.12, which uv used) |
| torch / torch CUDA / cuDNN | 2.14.1+cu130 / 13.0 / 92400 |
| `torch.cuda.is_available()` | True |
| Smoke test | `matmul sum = 1073741824`, exit code 0 |
| Locked installs | worker and `cu130` environments, exit code 0 |
| Drive | mounted; `oilspill/{datasets,runs,worker}` created |
| GitHub | clone with the token; API sign-in; first poll without errors |

At that time steps 6 and 7 did not display their subprocess output in Colab;
the self-test above was captured by rerunning it in a temporary cell.

**2026-12-06, rerun after the output fix** (notebook at `main` `2e238b0`;
steps 1–7 only, on a Tesla T4):

| Item | Result |
|---|---|
| Steps 1–5 | passed |
| Step 6 output | `uv` messages printed in the cell, ending with `Worker environment ready.` |
| Step 7 output | `Selected PyTorch extra: cu130`, the `uv` messages and the self-test, all printed in the cell |
| Self-test | Python 3.12.3, torch 2.14.1+cu130, torch CUDA 13.0, cuDNN 92400, `CUDA usable True` |
| GPU (as torch reports it) | Tesla T4, 14.6 GiB, compute capability 7.5 |
| Smoke test | `matmul sum = 1073741824` |

This run reused the worker and `cu130` environments left by the first run
(only `oilspill` itself was reinstalled), so a first-time install has not
yet been seen printed in the cell. Step 8 was not run. Other GPU types
(L4, A100) are untested.

**2026-12-06, first real jobs** (worker at `main` `119c511`, Tesla T4):

| Issue | Job | Result |
|---|---|---|
| #8 | `inspect_dataset` on `dartis` | `failed`, exit code 3: the Drive folder was named `DARTIS_2019_allfiles`, not `dartis`. Claiming, labels, status and result comments, and the log on Drive all worked. |
| #9 | `inspect_dataset` on `dartis` | `succeeded` on attempt 1 in 2.8 min; metrics posted, outputs on Drive. See [dataset_reports/dartis.md](dataset_reports/dartis.md). |

Shown working: the approval check (including the `pending-approval` label set
at issue creation), the token's write access, claiming, heartbeats,
checkout and environment sync at the job's commit, Drive reads and writes,
and reporting. Not yet tested: stale-job recovery after a disconnect, the
STOP file, and training jobs.
