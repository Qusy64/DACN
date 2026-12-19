# DACN experiment skills

Use these project skills to prepare, run, verify, or hand off a DACN experiment.
The Kaggle workflow is inspired by [odixe06/kaggle-skills](https://github.com/odixe06/kaggle-skills).
The data, partition, model, reporting, and authorization rules come from DACN.
Actual experiment settings come from the selected source, configuration, and
predeclared criteria.

| Skill | Use it for |
| --- | --- |
| [dacn-kaggle-notebook](dacn-kaggle-notebook/SKILL.md) | Prepare, launch with authorization, monitor, and continue a Kaggle experiment. |
| [dacn-run-audit](dacn-run-audit/SKILL.md) | Collect and verify one exact run, compare artifacts, and record a handoff. |
| [dacn-workstation-package](dacn-workstation-package/SKILL.md) | Prepare a standalone workstation release and guide the user through the university workflow. |

Start with [DACN protocol](DACN-PROTOCOL.md) for experiment settings and source
precedence. Use [run handoff](RUN-HANDOFF.md) to give another agent the run identity,
verified evidence, and next authorized action.
For experiments assigned across Kaggle contributors, use
[team operations](dacn-kaggle-notebook/references/team-operations.md).

## Agent discovery

The directories here are the source of truth. Keep the whole DACN workspace
available to the agent because the skills reference project files by paths from
the workspace root.

- Codex project discovery uses `.agents/skills/<skill>/SKILL.md`.
- Claude Code project discovery uses `.claude/skills/<skill>/SKILL.md`.
- For another compatible agent, use its documented project skill directory. If it
  reads files on request, start it at the DACN workspace and direct it to the
  desired `skills/<skill>/SKILL.md`, then give it the run handoff.

For automatic discovery, copy the three skill directories from this source to
the agent's project skill directory. Refresh those copies when this source
changes. Keep the shared protocol and handoff files in `skills/`. A copy is
workspace-specific and uses the same workflow for both agents.

[Agent Skills specification](https://agentskills.io/specification) ·
[Codex and Claude Code project skill paths](https://developers.openai.com/api/reference/cli)
