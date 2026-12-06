"""Fixed job entry points, one module per allowlisted job type.

The worker runs ``python -m oilspill.cli.<job_type>`` with arguments it builds
itself (see :mod:`oilspill.jobs.runner`). Each entry point writes
``run_info.json`` and, on success, ``metrics.json`` into its attempt folder.
"""
