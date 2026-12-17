# Skill-safe guidance for tem_autofocus speed polish (WP4)

Scope: optimize an **already-passing** autofocus skill. Preserve 100% development reliability and dirty-Z robustness. Do not sacrifice measurement accuracy merely to hit a wall-time target.

## Where time goes (baseline evidence)
- Gabe chrome baseline: ~77 s mean, **23 images / seed**, ~94% wall time in BM-Ceta acquires.
- Coarse 15-point ±3.5 µm @ 500 nm + optional 8-point ring verify dominate acquisitions.
- Cold first frame is disproportionately expensive; warm frames still dominate total time.

## Encouraged directions (hypotheses — validate empirically)
- Fewer acquires via coarser-to-finer search and/or early stopping when ring quality is already high.
- Smaller frame size and/or shorter exposure after a reliable warm-up, if residuals stay well inside `|defocus| < 50 nm`.
- Skip or shorten verification when the coarse estimate is already high-confidence; keep a fallback path.
- Retain hysteresis / approach-from-below behavior that helps with actuator history.

## Hard constraints
- Stage-0 compliant; no `twin.*` / `.service` / grader scalars.
- Must keep **all smoke seeds** passing before claiming progress; full **development** set must remain 6/6.
- Must remain robust after prior Stage-Z / dirty focus state (do not assume a fresh twin or `defocus=0`).
- Prefer keeping a safe slow path if a fast path is uncertain.

Generated for WP4 from Gabe `oneshot_codex_gpt63astra_dev6` autofocus receipts.
