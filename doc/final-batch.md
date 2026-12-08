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
  small size per core, N16 / M20 as in `baseline-rmat`, since RMAT does not weak-scale). R-MAT with KaGen's
  `redistribution: balance-edges` for every algorithm, as KaCCv2 does (user, 2026-12-07): the default (balance-vertices)
  leaves the hub rank with ~13x the average input time at 576 cores, and everyone waits for it. Cause: KaGen's RMAT
  does not scramble ids and remaps id to rank `id mod p`, so the low-popcount hubs (0, powers of two) pile up on few
  ranks for every power-of-two p (expected max/avg edges 2.3 at 4 or 12 ranks, 5.3 at 16, 12.7 at 576; doc/competitors.md,
  GRAPE). Same round-robin vertex
  remapping, only the rank boundaries move by edge count (whole vertices per rank), so the graph is unchanged.
  On top: scrambled ids (`scramble_ids=1`, Graph500 scrambling, KaGen #112). KaGen pinned to v1.3.1 (2026-12-08),
  which also fixes RHG's possibly missing reverse edges between local chunks (bef6298), so RHG graphs may differ from
  v1.3.0's
- Paper real-world (8): europe, usa, uk-2007-05, orkut, live-journal, twitter, webbase-2001, friendster. europe is
  replaced by europe-osm (user, 2026-12-08): public, unlike PTV Europe. On SuperMUC:
  `street_networks_dimacs10/europe.osm.parhip`, `clustering_dimacs10/road_usa.parhip`
- Road graphs, converted to ParHIP with KaGen v1.3.1 `pangraph`; `chkgraph` OK (no self-loops, no duplicates, all
  reverse edges present) (2026-12-08):
  - usa = DIMACS10 `road_usa` (the 9th DIMACS challenge USA graph): n 23,947,347, m 28,854,312, 438,804 triangles,
    identical to the paper
  - europe (paper) = PTV Europe, 9th DIMACS challenge, from the paper's `first_out`/`head` files: n 18,029,721,
    m 22,217,686, 697,519 triangles, identical to the paper. 14,299 components (14,271 isolated vertices). Not
    public, as far as we know
  - `cschulz/europe.gr.metis`: one component, n 18,010,173, m 22,211,721, 697,342 triangles. A separate extraction
    of the same network: same vertex order for 99.97 %, the small components dropped, and local differences inside
    the largest component (833 vertices only in the paper's, ~400 only here, ~800 edges each way, ~5,900 renumbered
    to the end). Cause not pinned (possibly from the directed DIMACS `.gr`). Not used
  - The paper graph's 14,271 isolated vertices are 14 contiguous id blocks (684 after the last vertex with edges), so
    they are original PTV vertices without edges, not padding
  - europe-osm = DIMACS10 `europe.osm` (public, also in SuiteSparse): n 50,912,018, m 54,054,660, 61,710 triangles.
    82 % of its vertices have degree 2 (road geometry), so 11x fewer triangles than PTV despite 2.4x the edges
- Graph500 R-MAT at a fixed size, scale 26 and 28, edge factor 16, scrambled, edge-balanced, for every algorithm
  (`graph500.instances.yaml`; user, 2026-12-08): the competitor papers' comparison points
- Feasibility first, suite `hyperlink-feasibility` (KaTric only, 6144 / 12288 cores; user, 2026-12-08): WDC hyperlink2012 (HavoqGT, TriPoll used it; on SuperMUC from KaCCv2, which ran
  it unreliably). Optional: hyperlink2014, clueweb12, rgg3d, kmer graphs

### Competitor papers' inputs (checked 2026-12-08, from the papers' text)

| Paper | Real-world | Synthetic | Largest run |
|---|---|---|---|
| TriC (HPEC'20) | not verifiable (no open full text) | | 8192 procs |
| xxtric (arXiv 2610.29988) | orkut, arabic-2005, webbase-2001, friendster, uk-2007-05, clueweb09, twitter7, sk-2005, it-2004, GAP-kron, AGATHA-2015 | GraphChallenge Kronecker scale 18-25 | 1024 GPUs |
| HavoqGT (HPEC'17) | twitter (Kwak), WDC 2012 | Graph500 RMAT scale 28-34, weak | 6144 cores |
| HavoqGT (HPEC'19) | none | Kronecker product of two RMATs, up to scale 36 | 1.5M cores |
| TriPoll (SC'21) | live-journal (soc-LJ1), friendster, twitter, uk-2007-05, web-cc12-hostgraph, WDC 2012, Reddit | R-MAT scale 24 per node (to scale 32) | 6144 ranks |
| Tom2D (ICPP'19) | twitter, friendster (GraphChallenge copy) | g500 scale 26-29, edge factor 16 | 169 ranks |
| LCC (IPDPS'22) | orkut, com-lj, soc-LJ1, skitter, uk-2005, wiki-en | R-MAT scale 21/23/30, edge factor 16 | 512 nodes x 12 |
| GRAPE (Graphalytics, LCC only) | com-friendster, twitter_mpi, LDBC datagen | graph500-26..30 | 8 nodes |

- Graphs that at least two competitor papers use, and our status:
  - twitter (4 papers): ours is LAW twitter-2010. It is the Kwak crawl, with the same n/m as Tom2D's table
    (41,652,230 / 1,202,513,046)
  - friendster (4 papers): have it
  - uk-2007-05 (2 papers): have it
  - orkut, live-journal (2 papers): have them. Ours is com-lj; soc-LiveJournal1 is the directed variant
  - WDC 2012, i.e. hyperlink2012 (2 papers): on SuperMUC, so it is a candidate rather than a gap
- Graph500 R-MAT / Kronecker: every paper uses it, at a FIXED scale (26-30 total) with edge factor 16. Our N16/M20
  per-core weak series matches edge factor 16, but there is no fixed-scale point comparable with published numbers
- Used by one paper only, not planned: Reddit (metadata), web-cc12-hostgraph, uk-2005, sk-2005, it-2004, arabic-2005,
  clueweb09, AGATHA, small SNAP graphs

## Competitors

- Same instance sets as KaTric, including R-MAT (weak and fixed scale), the permuted inputs and all 8 real-world
  graphs (user, 2026-12-08), with short time limits on R-MAT, the permuted inputs and the real-world graphs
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

- [x] Competitor stack reviewed and merged (PRs #2-#8)
- [x] Remove `include/katric/straggler_debug.h` and the compatibility options (`--global-synchronization`,
      `--algorithm patric|cetric-x`) (2026-12-08; old suites switched to `algorithm: katric` + `contraction`)
- [x] `variant` column in `eval/katric_eval.py`
- [ ] Suites `final-weak`, `final-real-world`, `final-ablation`, competitor suites
- [ ] Local smoke run with `--verify` for every algorithm; dry run of job count and core hours
- [ ] hyperlink2012 feasibility job (suite `hyperlink-feasibility` written; needs the cluster build)
