# Automated training pipeline: design (PROPOSED, not implemented)

Goal: Claude Code changes code and submits jobs. A Colab GPU worker runs them
and reports back through GitHub. Results land on Google Drive. Human approval
is kept wherever unreviewed code would otherwise run.

## 1. Components

```
Claude Code ──push branch / open PR──▶ GitHub repo ◀──review + merge── You
     │                                     │
     └──gh issue create (job spec)────▶ Issues = job queue ◀──"approved" label── You
                                           │
                       poll (read-only)    ▼
                                    Colab worker (GPU)
                                      │  checkout exact approved SHA
                                      │  run allowlisted entry point
                                      ▼
                                   Google Drive: runs/<job_id>/
                                      (checkpoints, logs, metrics, predictions)
                                      │
                      status + metrics summary as issue comments
                                      ▼
                         Claude Code reads results, proposes next job
```

## 2. Job queue: GitHub Issues

A job is an issue labelled `job`, with a YAML spec in its body:

```yaml
job_type: train            # allowlisted: train | evaluate | predict | inspect
config: configs/experiment/<name>.yaml
commit: <40-char SHA>      # must be reachable from main
resume: auto               # auto | never
```

State is tracked with labels and must follow
`job:pending-approval → job:queued → job:running → job:succeeded | job:failed | job:cancelled`.

Why Issues and not job files or Actions:

- Every state change and report is visible and timestamped in one place.
- Only accounts with triage rights or higher can add labels, so the
  `approved` label is a real approval gate.
- Workers and Claude Code both use the standard REST API (`gh`), so no
  extra service is needed.
- GitHub Actions runners have no Colab GPU. Actions is used only for CI tests.

## 3. Security model

| Risk | Control |
|------|---------|
| Arbitrary command execution | The worker never runs shell text from an issue. It parses the YAML, checks `job_type` against a hard-coded allowlist and maps it to a fixed Python entry point. `config` must be a path under `configs/experiment/`. |
| Unreviewed code | The worker runs only a `commit` that is reachable from protected `main` (i.e. merged via reviewed PR) **and** whose issue has the `approved` label, added by an allowlisted GitHub user (checked through the issue events API). |
| Job injection by outsiders | The worker ignores issues whose author or approver is not in `worker_allowlist`. The repository stays private. |
| Secret leakage | GitHub token kept in Colab Secrets. Use a fine-grained PAT scoped to this one repo: Issues read/write, Contents read-only, no push rights. Nothing secret is written to Drive logs or issue comments. |
| Data/weights in git | `.gitignore` plus a CI check that fails on large or binary files. Weights and datasets live only on Drive. |

Claude Code may push branches and open PRs and job issues. Merging to `main`
and adding `approved` stay with you, unless you later choose to delegate
approval of jobs whose code has already been merged.

## 4. Colab worker behaviour

1. Mount Drive and read the token from Colab Secrets.
2. Loop: find the oldest `job:queued` + `approved` issue and run the checks above.
3. **Claim**: add the `job:running` label and post a claim comment
   `{worker_id, started_utc}`. If another worker's claim comment comes first,
   back off.
4. `git checkout <commit>`, `pip install -e .`, run the entry point with
   `--run-dir /content/drive/MyDrive/oilspill/runs/<job_id>`.
5. Post a **heartbeat** comment every N minutes (edit one comment rather than
   adding new ones).
6. On finish, post a `metrics.json` summary, the Drive path and the final
   label. On an exception, post the last 50 log lines and `job:failed`.

### Disconnects and resuming

- If Colab is offline, jobs simply stay `job:queued`.
- If a `job:running` issue has no heartbeat for more than a set timeout,
  the next worker (or Claude Code) moves it back to `job:queued`.
- Training writes checkpoints to `runs/<job_id>/checkpoints/` every epoch
  (model, optimiser, scheduler, scaler, RNG states, epoch, best metric).
  With `resume: auto`, the job continues from the latest checkpoint, so an
  interrupted run costs at most one epoch.
- Each run directory holds the resolved config, seed, git SHA, `pip freeze`
  and the split file hash, so runs stay reproducible and comparable.

## 5. Honest limits

- **Colab cannot be started by Claude Code.** You open the worker notebook and
  run it, and it works the queue until the runtime ends (idle and maximum
  session limits depend on your Colab plan). Check that a long-running polling
  worker fits the Colab terms for your plan.
- GPU type and availability vary, so the worker records the GPU it got in
  every run, and comparisons note hardware differences.
- Claude Code cannot see Drive directly. It reads results from issue comments.
  Larger artifacts (prediction rasters) need either a Drive connector or a
  small sync step. Decide this later.

## 6. Build order

1. GitHub repo (private), branch protection on `main`, CI running `pytest`.
2. `oilspill.jobs`: job spec schema and validation, allowlist, state machine
   (unit-tested without GitHub).
3. Training run directory, checkpoint/resume and metrics logging (unit-tested on CPU).
4. Colab worker notebook plus a `worker.py` it calls.
5. Claude Code side: `scripts/submit_job.py` and `scripts/job_status.py` using `gh`.
6. Dry-run job (`job_type: inspect`) end to end before any real training.
