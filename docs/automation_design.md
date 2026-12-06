# GPU job automation: design

Status: **implemented (Phase 2).** Everything below is covered by unit tests
with a fake GitHub and a temporary folder standing in for Google Drive. The
Colab GPU environment, Drive mounting and GitHub sign-in were validated on a
real Colab Tesla T4 on 2026-12-06 (results in the setup guide's *Validation
record*); no job has run on Colab yet. Setup steps are in
[colab_worker_setup.md](colab_worker_setup.md).

```
Claude Code / you            GitHub                        Colab (you start it)            Google Drive
──────────────────           ──────────────────────        ─────────────────────────       ───────────────────
scripts/submit_job.py ──▶   issue: job, pending-approval
                             you relabel ▶ queued
                                                  ◀──poll── worker (code from main)
                             claim comment, running ──────▶ fetch exact commit
                                                            uv sync --frozen (lock)
                                                            python -m oilspill.cli.<type> ─▶ runs/<job_id>/…
                             heartbeat (status comment) ◀── heartbeat ────────────────────▶ lease.json
                             result comment, succeeded/failed ◀── report ─────────────────▶ DONE.json
```

## 1. Components

| Module | Responsibility |
|---|---|
| `oilspill.jobs.spec` | Job schema; parses the single ```` ```oilspill-job ```` YAML block in an issue body |
| `oilspill.jobs.states` | Label-based state machine |
| `oilspill.jobs.approval` | Submitter/approver/dataset/config/commit checks |
| `oilspill.jobs.github` | Minimal REST + GraphQL client (stdlib only) |
| `oilspill.jobs.layout` | Drive folder layout, atomic writes |
| `oilspill.jobs.lease` | Per-job lease with attempt number as fencing token |
| `oilspill.jobs.runner` | Fixed entry-point table, checkout, `uv sync`, subprocess, redaction |
| `oilspill.jobs.gpu` | `nvidia-smi` parsing, PyTorch extra selection, CUDA self-test |
| `oilspill.jobs.worker` | Poll / claim / execute / heartbeat / report / stale recovery; CLI |
| `oilspill.training.checkpoint` | Atomic, validated, resumable checkpoints |
| `oilspill.cli.*` | Entry points: `inspect_dataset` (works), `train`/`evaluate`/`predict` (exit 2: not implemented yet) |
| `configs/worker/worker.yaml` | Worker policy: allowlists, timings |
| `scripts/submit_job.py`, `job_status.py`, `setup_labels.py` | Local helpers using `gh` |
| `notebooks/colab_worker.ipynb` | Starts the worker in Colab |

## 2. Job specification

```yaml
job_id: train-20261206T101500Z-3fa2c1        # <type>-<UTC timestamp>-<6 hex>, unique
job_type: train                               # inspect_dataset | train | evaluate | predict
commit: 0123456789abcdef0123456789abcdef01234567   # full SHA, must be on main
config: configs/experiment/resnet50_dartis.yaml    # under an allowed prefix for the type
dataset: dartis                               # allowlisted ID -> <drive>/datasets/dartis
output_dir: runs/train-20261206T101500Z-3fa2c1     # must equal runs/<job_id>
created_utc: "2026-12-06T10:15:00Z"
resume: auto                                  # auto | none | ckpt-000012.pt (own checkpoints only)
```

Rejected:
- unknown, missing or **duplicate** keys, and non-string values;
- issue bodies containing HTML comments (`<!-- -->`), which GitHub hides when
  rendering, so a reviewer could see a different spec from the one parsed;
- non-ASCII characters where ASCII is expected (e.g. Arabic-Indic digits in a job ID);
- unsupported job types;
- short or uppercase SHAs;
- path traversal, absolute paths, backslashes, symlinks or wrong prefixes in `config`;
- any `output_dir` other than `runs/<job_id>`;
- future timestamps;
- specs over 4 KB;
- zero, or more than one, spec blocks in an issue;
- YAML tags such as `!!python/object` (only a `SafeLoader` subclass is used).

Bodies saved by the GitHub web editor use CRLF line endings; they are
normalised before parsing.

## 3. States (labels)

Each job issue has `job` plus exactly one state label:

| From | To | Who |
|---|---|---|
| `pending-approval` | `queued` | **you** (approval) |
| `pending-approval` / `queued` | `failed` | worker (rejected: invalid, unapproved, duplicate) |
| `queued` | `running` | worker (claim) |
| `running` | `succeeded` / `failed` | worker (result) |
| `running` | `queued` | worker (stale-job recovery) |

`succeeded` and `failed` are terminal; a retry is a new job. Any other
transition raises `InvalidTransition`. Exception: if Drive's `DONE.json`
says a job already finished, the label is set to match it, with a comment, so
lost label updates cannot cause a re-run.

## 4. Security model

**Untrusted:** issue bodies, comments, labels by non-approvers, everything the
GitHub API returns, job code's output. **Trusted:** the worker's code and
`configs/worker/worker.yaml` from `main` (changed only by reviewed PRs), and
the code at job commits that are on `main`.

| Threat | Control |
|---|---|
| Arbitrary command execution | No shell anywhere (`subprocess` with argument lists; ruff's shell/eval/pickle/unsafe-YAML rules run in CI). Job type → fixed module in `runner.ENTRY_POINTS`; the issue never supplies a command, module or executable path. |
| Running unreviewed code | The job's `commit` must be reachable from `main` (GitHub compare API) **and** the checkout is verified with `git rev-parse`. |
| Job runs other code than its commit | Job environments are shared by commits with the same `uv.lock`, so `oilspill` is reinstalled from the job's checkout on every sync and the worker then checks that `import oilspill` resolves inside that checkout. A cached checkout is reused only if `git status` shows it unmodified. |
| Running a job nobody approved | See *Approval rule* below. The author must also be an allowlisted submitter. |
| Hidden or ambiguous spec text | One fenced block only; HTML comments and duplicate YAML keys are refused, so what a reviewer sees is what runs. |
| Path tricks | Strict ASCII-only regexes; dataset and output folders are derived, not supplied; config resolved inside the checkout, symlinks rejected. |
| Forged worker messages | Claim/status marker comments count only if written by the worker's own GitHub account. |
| Duplicate execution | (1) unique `job_id` across all job issues; (2) `DONE.json` blocks re-runs (an unreadable `DONE.json` also blocks them); (3) no claim while another attempt's lease is fresh; (4) claim comment + settle delay, earliest claim wins; (5) Drive lease with increasing attempt numbers (fencing), read back after writing: a superseded attempt is stopped at its next heartbeat (its whole process group is killed), and `save_checkpoint(guard=…)` refuses to write for it. |
| Retry runs a changed job | Attempt 2+ must have exactly the spec recorded in `job.json` at the first claim; otherwise the job fails. |
| Secret leakage | Token read from Colab Secrets in the notebook and passed to the worker **on stdin** (an environment variable would stay readable in `/proc/<pid>/environ`); **not** passed to job processes (environment allowlist); sent to git via environment-scoped config, never on a command line or in `.git/config`; logs redacted (`ghp_…`, `github_pat_…`, `Authorization:` headers, the token itself and its base64 form) before posting or printing. |
| Unsafe checkpoints | `torch.load(weights_only=True)` only: a pickled object that would run code is refused (tested). |
| Over-privileged token | Fine-grained PAT, one repository: Issues read/write, Contents read, Metadata read. Nothing else (see setup guide). |

### Approval rule

`approval.find_approval` reads the issue's label events (`/issues/{n}/events`)
and the body's last edit time (GraphQL `lastEditedAt`; the creation time if
never edited). A job is approved only if:

1. the **most recent** `queued` label event is by an allowlisted approver.
   Revoking an approval (removing `queued`) and having someone else add it
   back is therefore not an approval. The worker's own stale-job re-queues are
   skipped when the worker uses a separate account;
2. that event is **strictly later** than the last body edit, so any edit
   after approval revokes it, and an issue created with `queued` already set
   is not approved;
3. the issue was labelled `pending-approval` before that event (it went
   through review).

Logins are compared case-insensitively, as GitHub does. A collaborator who is
not an approver can still add `queued`, and the job is then rejected
(`failed`): a nuisance, not a way to run code.

### Known limitations

- **One GitHub identity.** If the worker uses your personal token, its actions
  appear as you, and GitHub cannot tell worker label changes from yours. In
  that setup a stale-job re-queue looks like a fresh approval; to compensate,
  later attempts must match the spec recorded at the first claim. A separate
  bot account for the worker (with the same token permissions) removes this
  ambiguity and makes the audit trail clearer.
- **Job code can read the worker's secrets.** Colab runs everything as
  `root` in one VM. The token is kept out of job environments, command lines
  and files, but job code could still read it from the worker's or the
  notebook kernel's memory. This is why only reviewed commits on `main` run.
- **Label events at issue creation.** Rule 3 relies on GitHub recording a
  `labeled pending-approval` event when `submit_job.py` creates the issue
  with that label. If it did not, approvals would fail closed (jobs rejected,
  nothing run). To be confirmed on the first real job.
- **Approval by Claude Code is prevented by policy, not technically.** Claude
  Code submits jobs with your `gh` login, which can also add labels. It is
  instructed never to add `queued`; GitHub cannot enforce that.
- **The repository is public.** Anyone can read job issues, comments, metrics
  and logs (redacted for secrets). Anyone can open issues, but non-submitters'
  jobs are rejected, and only collaborators can add labels. Making the repo
  private is recommended.
- **Drive is not transactional.** Leases and markers use atomic rename where
  Drive supports it, but two workers acting at the same moment are not
  strictly excluded. **Run one worker at a time.**
- Job code at an approved commit runs with full access to the Colab runtime
  and the mounted Drive. Approval of the commit (PR review) is the control.

## 5. Execution on Colab

1. The notebook clones `main` and installs the worker into its own venv (base
   dependencies only, Python 3.12). Jobs cannot modify the worker.
2. `nvidia-smi` → driver's maximum CUDA → PyTorch extra (`cu130` if ≥ 13.0,
   `cu126` if ≥ 12.0, otherwise stop with a diagnostic). No CPU fallback.
3. Per job: fetch the exact commit to `/content/oilspill-worker/src/<sha>`, run
   `uv sync --frozen --no-dev --extra <cu…>` into a venv keyed by the commit's
   `uv.lock` hash (reused across jobs with the same lock), run
   `uv run --frozen --no-sync python -m oilspill.cli.<type> …`.
4. Output goes to Drive, `runs/<job_id>/attempts/<n>/` (log, outputs,
   `metrics.json`, `run_info.json`); checkpoints to `runs/<job_id>/checkpoints/`.

**CPU CI vs GPU runtime.** Both use the same `uv.lock`. The differences:
- the PyTorch build: `+cpu` in CI, `+cu130` or `+cu126` on Colab;
- NVIDIA runtime libraries, which only the CUDA builds install;
- the Python patch version (CI's `setup-python` 3.12 vs the 3.12 uv finds on
  Colab: the runtime's system Python 3.12.3 in the first validation).

All other packages are identical. Colab's preinstalled packages (Python 3.13,
torch 2.14.1+cu130) are not used by jobs.

## 6. Heartbeats, disconnects and recovery

- While a job runs, the worker refreshes `lease.json` on Drive and edits its
  status comment every `heartbeat_seconds` (120 s).
- **Colab disconnects / you interrupt:** the job stops; its issue stays
  `running`. The next worker poll (any worker) sees no heartbeat for
  `stale_after_minutes` (30) and moves it back to `queued` with a comment.
  The next attempt takes the lease with attempt `n+1` and, with
  `resume: auto`, continues from the newest checkpoint.
- "Last heartbeat" is the newest sign of life from **any** attempt (lease,
  claim or status comment), so a claim for attempt `n+1` that lost the lease
  race cannot make a healthy attempt `n` look dead.
- A transient Drive I/O error during a heartbeat is logged and retried at the
  next interval; only a real takeover (`LeaseLost`) stops the job. An
  unreadable lease file is treated as held (no claim) until a person
  inspects it.
- After `max_attempts` (3) the job is marked `failed`.
- **No worker running:** jobs just wait in `queued`; nothing is lost.
- A job finished but its label update failed: `DONE.json` wins; the label is
  corrected and the job is not run again.

## 7. Checkpoints

`oilspill.training.checkpoint.save_checkpoint` writes `ckpt-NNNNNN.pt`
atomically (temp file, `fsync`, rename), with model, optimizer, scheduler, AMP
scaler, epoch, global step, Python/NumPy/PyTorch/CUDA RNG states, and
metadata: job ID, commit, config SHA-256 and data fingerprint (the split
file's `manifest_sha256`). `load_checkpoint` uses
`torch.load(weights_only=True)`, checks the metadata and that every requested
state (scheduler, scaler, RNG) is present **before** touching the model, and
refuses a checkpoint from a different job, commit, config or data.
`load_latest_checkpoint` skips a newest file that cannot be read (e.g.
truncated) and uses the previous one; a readable checkpoint from a different
run is an error, never skipped. Temp files from a hard kill are ignored by
discovery and removed by `remove_stale_temp_files`.

**Verified on CPU (unit tests):** 3 steps + save + load into a fresh process
state + 3 steps gives bit-identical weights and learning rate to 6
uninterrupted steps (AdamW, StepLR, dropout, all three RNGs); an
interrupted save leaves the previous checkpoint and no partial file; a
damaged newest checkpoint falls back to the previous one; every identity
mismatch is refused without modifying the model; a pickled callable is
refused and never executed. **Not yet verified:** an interrupted GPU training
run resuming (CUDA RNG restore runs only on a GPU). Training code (a later
phase) must call `save_checkpoint` with a lease guard.

## 8. Not implemented yet

- `train`, `evaluate`, `predict` entry points (they exit with code 2).
- Artifact sync from Drive back to the repository (results are read from
  issue comments; large outputs stay on Drive).
- A GitHub Actions check that rejects job issues automatically (the worker
  does the validation).
