"""GPU job queue: GitHub Issues -> Colab worker -> Google Drive -> GitHub.

Security model (see docs/automation_design.md):

* Issue bodies are untrusted data. A job is a small YAML spec validated
  against a strict schema; nothing from an issue is ever executed.
* The worker maps each allowlisted job type to a fixed Python entry point.
* A job runs only after an allowlisted approver labels it ``queued``, and only
  at a commit reachable from the protected base branch.
"""
