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
2. Run all cells (*Runtime → Run all*). Each step stops with an explanation if
   something is wrong:
   - **No GPU:** the runtime type isn't a GPU.
   - **Missing secret:** `GITHUB_TOKEN` isn't set or doesn't have notebook access.
   - **CUDA unusable:** the GPU check in step 7 failed.
3. Step 7 prints the GPU name, driver and maximum CUDA version, the chosen
   PyTorch build (`cu130` or `cu126`), the torch and CUDA versions, and a GPU
   smoke test. **Keep this output the first time:** it's the evidence that
   Colab GPU compatibility actually works.
4. Step 8 runs the worker. Keep the browser tab open. Colab ends idle sessions
   and caps total session time, depending on your plan.

**Stopping the worker:**
- **Graceful:** create an empty file `oilspill/worker/STOP` in Drive. The worker
  stops after the current job.
- **Immediate:** press stop on cell 8. A running job stays `running` and is
  recovered automatically after 30 minutes.
- **Idle:** the worker stops by itself after `MAX_IDLE_MINUTES` (60) with no jobs.

## Submitting and approving jobs

From a local clone (or ask Claude Code):

```powershell
uv run python scripts/submit_job.py --type inspect_dataset --dataset dartis --config configs/inspect/default.yaml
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
- Not yet run on a real Colab GPU. The CUDA build choice is based on Colab's
  published runtime list (driver with CUDA 13.0, torch 2.14.1+cu130) and the
  `nvidia-smi` check.
- Run one worker at a time. Duplicate protection is strong but not strictly
  guaranteed on Google Drive.
- See *Known limitations* in the design document for the security assumptions.
