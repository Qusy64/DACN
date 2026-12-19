---
name: dacn-workstation-package
description: Prepare or review an authorized DACN workstation release and guide its local validation, user-run Slurm submission, monitoring, and backup. Use for standalone packages or workstation deployment commands.
---

# DACN workstation packages

Work from the DACN root. Read `skills/DACN-PROTOCOL.md` and the “Mandatory HPC
procedure: five ordered steps” section of `AGENTS.md`. Use the approved package
builder and the selected method's actual configuration. The user controls
remote access, upload, and submission.

1. Choose resources with the user using measured needs when available. Explain
   the planned partition, accelerator slice, processor allocation, memory, and
   wall time. Follow the university's shared-account constraints and the latest
   user instructions for the selected job.
2. Reuse the standalone packaging path. Validate the delivered code on the
   local CPU, check the workload and dependencies, and verify the archive and
   package manifest after extraction. Keep the scientific protocol, data
   identity, output paths, and scope explicit. Preserve the original Kaggle
   notebooks. Separate upload, extraction, and read-only preflight commands
   from real submission commands.
3. Present an explicitly labeled real submission command only for an authorized,
   reviewed experiment. State job count, workload, resources, and wall time.
   Respect the existing submission interval and account limits. The user runs
   the command; never queue work through remote tooling.
4. Use the exact Slurm job ID and output path for monitoring. Ask the user for
   the relevant scheduler and log output when live state is needed. Separate
   pending, active, failed, and completed states.
5. Use `skills/dacn-run-audit/SKILL.md` for final-round validation, backup
   verification, and handoff. Keep cleanup separate and explicitly authorized.
