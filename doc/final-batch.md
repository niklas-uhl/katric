# Final SuperMUC-NG batch (December 2026)

SuperMUC-NG shuts down at the end of 2026. The final KaTric and competitor runs come first, from one branch and one
binary (the competitor stack, once reviewed). Algorithm ideas follow in the remaining time and are not a
prerequisite for this batch.

## Configurations (up to 12k cores first)

- Full sweep: DiTriC and CETRIC (`--contraction`), each direct and grid, as
  - paper: the paper's settings on BriefKAsten, no rebalancing (`--primary-cost-function none`), no trimming
  - new: current defaults (IDPD, `--rebalance-threshold 1.5`, degree-bound pre-check, trimming on)
- Ablation, at a few core counts only (~768 and 6144): paper + trimming only, paper + rebalancing only, and the
  paper settings on the legacy queue (`--message-queue legacy`, the original code path)

## Inputs

- Paper weak scaling: rgg2d, RHG (gamma 2.8), GNM (`paper-weak-scaling.instances.yaml`)
- New: permuted rgg2d / RHG (no locality, as in `phases`) and R-MAT / Graph500 (every competitor paper uses it;
  small size per core, N16 / M20 as in `baseline-rmat`, since RMAT does not weak-scale)
- Paper real-world (8): europe, usa, uk-2007-05, orkut, live-journal, twitter, webbase-2001, friendster. Verify the
  europe / usa paths against KaCCv2's instance files
- Feasibility first, one small job: WDC hyperlink2012 (HavoqGT, TriPoll used it; on SuperMUC from KaCCv2, which ran
  it unreliably). Optional: hyperlink2014, clueweb12, rgg3d, kmer graphs

## Competitors

- Same instance sets as KaTric, including R-MAT and the permuted inputs, with short time limits on those two
- Square-p suites for Tom2D, GRAPE with 1 rank per node plus threads. HavoqGT runs at 48 ranks per node like everything
  else (IPDPS'23 used 32; user, 2026-12-03)

## State 2026-12-03 (end of day)

- PRs #2-#4 (TriC, HavoqGT, xxtric) squash-merged into `chore/modernize`; local branch rebased onto them. #5-#8
  (LCC, TriPoll, Tom2D, GRAPE) still carry the original commits of 1-3: restack them onto the squash merges
  (`git rebase --onto origin/chore/modernize competitors/3-xxtric competitors/4-lcc`, then upward)
- HavoqGT pin bumped `a06e177` -> `2f41a65` (fork `katric`: `3e8fefd` vertex 0 may be a delegate, which RMAT hits;
  `2f41a65` `vertices_end()` in one scan). Was only in KaCCv2's pin before. Local Debug build with TriC + HavoqGT +
  xxtric: 152/152 ctests pass
- Suite `verify-competitors` (+ instances): TriC x4 variants, HavoqGT (48 ranks per node), xxtric, KaTric control;
  6 generated inputs + live-journal; `--verify`, 2 iterations; 96 cores, 2 packed test jobs (29.5 + 9 min). Run
  command in the suite header. Cluster build needs `-DKATRIC_COMPETITOR_{TRIC,HAVOQGT,XXTRIC}=ON` (+ Boost)
- Next: user runs `verify-competitors`; review #5-#8 after restack

## State 2026-12-04

- All competitors merged into `chore/modernize` (#2-#8). Preset `experiments-competitors` (= `experiments` with every
  `KATRIC_COMPETITOR_*` on) builds the one binary for the batch
- Nothing ran yet. Next: `verify-competitors` + `verify-competitors-grape` (3 packed test jobs, 144 cores, now with LCC,
  TriPoll, Tom2D, GRAPE) and `competitors-first-look` + `-grape` (24 micro jobs, 144 / 576 cores). Run commands in the
  suite headers
- verify-competitors job 1 (2026-12-04): no wrong count (rgg2d, RHG, plain + permuted). Most failures were timeouts
  of --verify's sequential reference (~35 s of the 40 s limit on permuted inputs); xxtric's published buffer size
  (-1, no cap) runs out of memory on permuted RHG. --verify dropped: counts are compared with KaTric's on the same
  graph (`eval/katric_eval.py --counts`). KaGen graphs depend on the number of ranks, so GRAPE (1 rank per node)
  gets a KaTric control at its rank count in verify-competitors-grape

## Before building

- [ ] Competitor stack reviewed and merged (PRs #2-#8)
- [ ] Remove `include/katric/straggler_debug.h` and the compatibility options (`--global-synchronization`,
      `--algorithm patric|cetric-x`)
- [ ] Suites `final-weak`, `final-real-world`, `final-ablation`, competitor suites; `variant` column in
      `eval/katric_eval.py`
- [ ] Local smoke run with `--verify` for every algorithm; dry run of job count and core hours
- [ ] hyperlink2012 feasibility job
