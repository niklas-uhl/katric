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

## Competitor configurations (2026-12-08)

Sources: the papers' and READMEs' own settings (doc/final-batch.md, "Competitor papers' inputs"), first look
(competitors-first-look_26_12_04), second look (`competitors-second-look`, pending).

- TriC: the README recommends the default build (= `plain`, `cfastric.hpp`) or the aggregate-buffered versions, and
  AGGR_BUFR_INRECV to avoid double counting. HPEC'20 (Ghosh & Halappanavar, ~/Documents/References/Ghosh2020): the
  plain all-to-all version, real-world graphs from SuiteSparse (com-orkut, com-friendster, uk-2005, arabic-2005, ...)
  on 256-8192 processes, edge-balanced vertex distribution. HPEC'22 (Ghosh, Ghosh2022a): "updated" buffered approach
  (fixed buffer per neighbouring process, Iprobe, associative container of remote edges, Testsome, Ibarrier), buffer
  "2^21 (2MiB)", adjusted to the maximum over ranks of min(2 ghosts, size) -- that adjustment is in `hash2`
  (AGGR_HASH2, `hashfastric2.hpp`) and `inrecv` only, so `hash2` is the closest match; `buffered` (AGGR_BUFR) is the
  same protocol without it. Its Bloom filter option estimates (not exact): out. The LCC paper ran plain where it fit
  and "TriC Buffered" for scale-free graphs (largest buffer up to 16 MiB, `-b`); xxtric's paper compares with TriC
  at the same buffer sizes. Buffer unit: 8-byte entries per neighbouring rank (TriC default 8000 = 64 KB). First look:
  plain out of memory / timeout on RHG and aborted on (unscrambled) R-MAT; inrecv timed out on everything but rgg2d
  -> dropped
- O(n) memory per rank (user, 2026-12-08: use the non-O(n) variants where feasible):
  - TriC buffered / hash2: every vertex's neighbour id range on every rank (16 n bytes; p MiB per rank at 2^16
    vertices per core, ~3 GB at 3072) -> `--tric-sparse-ranges` (same pruning, messages, count). TriC plain: all
    remote wedges at once (O(wedges), by design, no switch)
  - xxtric: the same `erange_` allreduce over 2 n entries -> `--xxtric-sparse-ranges` (TriC's `vertex_ranges.hpp`
    ported, 2026-12-08; checked against `erange_` on every lookup)
  - No A/B of the sparse ranges in the batch: they change only memory (and a hash lookup per ghost range)
  - LCC: `--lcc-trim-memory`; GRAPE: `--grape-local-vertex-map` (GRAPE's own local loader, vertices hashed to ranks)
  - HavoqGT, TriPoll, Tom2D: no O(n) state per rank (Tom2D O(n / sqrt p) by design)
- HavoqGT R-MAT timeout (first look, 144 and 576): "Number of Delegates: 0" with the threshold 2^20, which is
  HavoqGT's own default (ingest_edge_list, generate_rmat). Not the cause: Pearce HPEC'17 counts on the degree-ordered
  graph without delegates ("a simple 1D partitioning of the DOD graph is now feasible"), and its max out-degree is
  small (665 at scale 20). The cause is volume: one visitor per wedge, and R-MAT has 8.6x the wedges per edge of GNM
  at scale 20 (78 vs 9.1, numpy estimate, Graph500 parameters), more at larger scale; GNM already took 25 s at 144.
  Plus the hub ranks of the unscrambled, vertex-balanced input
- TriPoll: the paper does not name a routing scheme (24 processes per node); YGM's paper (Pearce et al. HPEC'19)
  reports NLNR scaling better. Both `none` and `nlnr` run (user, 2026-12-08). First look: none faster up to 576,
  nlnr improving with p (GNM 39 -> 17 s vs none 7.5 -> 9.6 s); R-MAT at 576 out of memory with both
- GRAPE: `--grape-global-count` no difference (live-journal 24.4 vs 24.8 s) -> published setting only
- Second look, RHG (2^16 vertices / 2^20 edges per core), s: KaTric 0.38 / 0.38 (144 / 576), Tom2D 2.9 / -, TriPoll
  none 6.0 / -, nlnr 28.9 / -, HavoqGT 29.4 / 18.8, LCC (trimmed) 46.1 / 22.0; TriC plain out of memory
  (`bad_alloc`, O(wedges) send buffer); TriC buffered, hash2 (8000 and 2^21) and xxtric, all with sparse ranges:
  timeout (180 s) at both. Counts all equal KaTric's
- Their RHG timeouts are slow, not a hang (local, 8 ranks, Release, `--iterations 1`, same RHG per rank, all counts
  correct): KaTric 2.0 s, xxtric 3.1 s, TriC hash2 41.5 s, buffered 48.0 s. Caliper: TriC hash2 32.2 s in
  `preprocessing` (the constructor's local counting), 8.0 s in `counting`; xxtric 2.9 s / 0.2 s. Cause, as published:
  the local counting checks every pair of neighbours of every local vertex (sum of deg^2, no degree ordering) and
  each check scans a neighbourhood linearly; xxtric does the same loop but breaks/skips with the id ranges and uses
  binary search. The hub's wedges grow superlinearly with n in weak scaling (RHG max degree ~ n^(1/(gamma-1))), and its
  rank sets the time (xxtric local counting min/avg/max 0.9 / 1.3 / 2.9 s on 8 ranks). Nothing to fix: it is their
  algorithm
- Second look, 144 cores, R-MAT / twitter (s): KaTric 7.8 / 119, Tom2D 3.0 / 27, TriPoll none 16.7 / out of memory,
  nlnr 98.7 / out of memory, LCC 148 / timeout, HavoqGT timeout / timeout, TriC (all) and xxtric timeout or out of
  memory. GRAPE (3 x 48): RHG 27.2 s, with the local vertex map 63.7 s; R-MAT ~195 s; twitter, uk-2007-05 timeout.
  KaTric's count control at 3 ranks timed out except on RHG
- **KaTric on twitter (144 cores):** after the primary load balancing (IDPD) one rank holds 7.3 M vertices (avg 0.29 M)
  and 115.6 M of 1.2 B oriented out-edges (13.8x avg), peak RSS 7.5 GB (avg 1.1 GB); it spends 38.6 s in
  `primary_load_balancing`, the others wait 36 s in the degree exchange, global phase 69 s (termination avg 39 s).
  Locally (8 ranks) IDPD does what it should on unscrambled R-MAT (wedge checks max/avg 3.63 -> 1.06, global phase
  23.2 -> 9.7 s) and does not trigger on scrambled R-MAT. Hypothesis: IDPD gives vertices without in-edges cost 0
  (after degree orientation: the low-degree followers), and the prefix split by cost puts a long contiguous run of them
  on one rank. Suites `lb-twitter` (none / N / IDPD) and `hyperlink-no-lb` (6144, none) queued
- `--primary-edge-weight b` (2026-12-08, default 0 = unchanged): when the primary load balancing redistributes, it
  splits by (1 - b) cost/C + b degree/M, so each rank gets at most about avg/b edges and avg/(1 - b) cost; the
  rebalance decision stays on the cost. Local (8 ranks, unscrambled R-MAT N=20, M=24, IDPD): b = 0 identical to before;
  b = 0, 0.25, 0.5: out-edges max/avg 2.20 / 2.00 / 1.80, wedge checks max/avg 1.06 / 1.11 / 1.20, 22.0 / 22.1 / 23.0 s,
  same count. Suite `lb-twitter-edge-weight` (b = 0.25, 0.5 on twitter, 144 cores)
- lb-twitter (144 cores, DiTriC): none 245 s (wedge checks max/avg 7.4, out-edges 1.5, termination avg 154 s), N timeout
  (300 s), IDPD 119 s (wedge checks 1.32, but out-edges 13.8, vertices 25x, peak RSS 7.2 GB vs 1.0 avg, 38.5 s in
  primary_load_balancing on that rank, global phase 72 s). IDPD balances the work and halves the time; the pile-up
  costs the rest
- lb-twitter-edge-weight (144, DiTriC, IDPD): b = 0.25 79.7 s (out-edges max/avg 4.9, vertices 8.1, wedge checks 1.60,
  peak RSS 2.3 GB, primary_load_balancing max 14.5 s, global phase 60 s), b = 0.5 90.9 s (out-edges 2.8, wedge checks
  2.14), b = 0 119 s. With b = 0.25 the global phase is mostly work every rank has: per rank on average 23 s handling,
  17.6 s sending (221 M words), max/avg ~1.5; no longer the pile-up
- D (edge balancing as cost) is `none` on the edge-balanced inputs (files, scrambled R-MAT): twitter 245 s, wedge
  checks 7.4x; b -> 1 is D. Suite `edge-weight-check` (b = 0, 0.25, 0.99 ~ D): scrambled R-MAT and RHG at 576 / 3072,
  twitter and uk-2007-05 at 576; decides whether b = 0.25 becomes the default
- edge-weight-check, 576 cores (s, b = 0 / 0.25 / 0.99): twitter 47.1 / 24.9 / 61.0, uk-2007-05 24.0 / 19.5 / 66.0;
  R-MAT 13.2 / 13.2 / 13.3 and RHG 0.3 / 0.4 / 0.3 do not rebalance (counter `rebalanced` 0: IDPD's check finds
  nothing to fix), so b changes nothing there. twitter b = 0: out-edges max/avg 20.0, LB max 14.7 s, degree-exchange
  wait 13.2 s; b = 0.25: out-edges 5.1, wedge checks 1.62, peak RSS 0.7 vs 2.1 GB. D (0.99) balances edges (1.8 / 2.0)
  but not work (wedge checks 7.7 on twitter, 49 on uk). All counts equal. 3072 pending
- hyperlink-no-lb (6144, `--primary-cost-function none`): killed like hyperlink-feasibility, right after KaGen's
  input. So not (only) the load balancing. The kill reports cover ~100 nodes, but Hydra SIGKILLs every rank after the
  first death, so they do not locate it; KaTric logs nothing before the end of a run, and peak_rss_kib is only
  recorded in the global phase. Unknown: which phase, and whether it is the hub's rank (111 M edges) or all nodes
- Estimate (2026-12-08): peak RSS ~45-60 B per directed input edge on average (twitter 144: 1.0 GB / 16.7 M edges;
  uk-2007-05 576: 0.5 GB / 11.5 M); budget ~1.9 GB per rank (96 GB, 48 ranks). hyperlink2012 (224.5 B directed edges):
  6144 cores 1.6-2.2 GB per rank (killed, consistent), 12288 0.8-1.1 GB plus the hub's rank (~95 M edges, 4-6 GB): fits.
  No smaller core count in the 48 x 2^k series; 6144 only with fewer ranks per node or less memory per edge (the
  pristine input is kept next to KaTric's graph for repeated iterations: ~8-16 B per edge). `--log-memory` (peak RSS
  max / avg / rank after the input and each phase) and suite `hyperlink-memory` (6144, 12288; `--max-cores 12288`,
  kaval's default cap is 8000)
- The papers that ran WDC 2012 (HavoqGT HPEC'17, TriPoll SC'21) used LLNL Catalyst: 24 cores and 128 GB DRAM per node
  (5.3 GB per core) plus 800 GB NVRAM (HavoqGT kept the input there). Their 6144 cores = 256 nodes, 32 TB DRAM; ours =
  128 nodes, 12 TB. Same node count on SuperMUC = 12288 cores (~24.5 TB): the fair comparison
- Static trace of `Graph::from_kagen`: keeps the input (8 E), builds adjncy (8 E), and collects (head, position) pairs of
  the cut edges with `emplace_back`, no `reserve` (16 cE, up to 48 cE while reallocating), plus ghost ids: up to
  ~64 B per edge, vs ~16 B for the graph it builds. Fix if needed: reserve (count the cut edges first), or sort 8-byte
  positions by head. But locally (4 ranks, scrambled R-MAT, 15.9 M edges per rank) KaGen's own peak was 66 B per edge
  (generator + redistribution, not the ParHIP reader), and from_kagen added only 130 MiB on top; `hyperlink-memory`
  at 6144 tells which (no "after input and ingest" line: KaGen; no "after input_graph" line: from_kagen)
- Measured locally instead (user: no further large run; 4 ranks, 64-bit ParHIP file of scrambled R-MAT N=21 M=25 via
  the KaGen app, 15.9 M directed edges per rank, `--log-memory`, assertions off as on the cluster): KaGen's ParHIP
  reader peaks at 144 MiB (lean); from_kagen was the peak at 708 MiB (~44 B per edge). New from_kagen (only the 8-byte
  heads of the cut edges, reserved once, sorted and unique into the ghost ids; each cut edge's handle by binary
  search): 366 MiB, whole run 457 MiB (~26.5 B per edge), counts unchanged, 89 ctests pass; costs 1.7 s instead of
  0.9 s for from_kagen here (+5 % of the run). Old + exact reserve only: 463 / 611 MiB, 0.9 s. hyperlink2012 at 6144
  then needs ~1 GB per rank plus MPI and the hub's rank (~3 GB): should fit
- Then (user: "why not absl::flat_hash_set of the ghosts?"): ghosts collected in a flat_hash_set, sorted, cut edges
  mapped via a flat_hash_map gid -> handle. Back to back on the same graph: from_kagen 0.20 s (binary search 1.5 s,
  old 0.9 s), peak after input_graph 307 MiB (binary search 366), whole run 453 MiB. Memory scales with distinct
  ghosts instead of cut edges; the map adds 19-39 B per distinct ghost (17 B slots, load 7/16 to 7/8) on top of
  the binary search's peak, which only matters when nearly every cut edge has its own ghost
- Next: rebuild, suite `memory-check` (twitter, uk-2007-05 at 576, `--log-memory`, hyperlink-memory's config) for the
  bytes per edge on the cluster; at about 30 B or less run `hyperlink-memory --cores 6144` only, else 12288
- memory-check, 576 cores (avg / max MiB per rank; avg edges per rank): twitter (4.2 M) after input_graph 200 / 362,
  whole run 333 / 1524 (rank 3), 48.5 s; uk-2007-05 (11.5 M) 266 / 308, whole run 495 / 1474 (rank 444), 19.0 s. Counts
  as before. Graph construction no longer the peak; the max jumps in primary_load_balancing (IDPD's edge imbalance).
  Whole run above ~85 MiB of MPI etc.: 37 B per edge (uk), 62 B (twitter). Recommended 12288 with b = 0.25; user: try
  6144 first. `hyperlink-memory` now b = 0.25, 6144 only
- hyperlink-memory (b = 0.25; avg / max MiB per rank): 6144 killed (77 s) after the line "after input_graph" (742 /
  4703), i.e. in primary_load_balancing. 12288 ran through: 389.9 s, 9,648,842,110,027 triangles; input 947 (max) ->
  input_graph 423 / 4709 (rank 11950) -> load balancing 813 / 5112 (rank 12050), flat afterwards. Load balancing
  doubles the average (old graph, new graph and buffers at once): at 6144 ~1.5 GB per rank plus the hub ranks.
  Hub rank (111 M edges, 97.6 M cut, max degree 95 M): from_kagen 36.7 s (avg 0.66) and ~34 B per edge, the hash
  set / map's worst case (nearly every cut edge its own ghost). Times (max): input 86 s (outside total), input_graph
  36.7, primary_load_balancing 82.4 (cost function communication 42.4), preprocessing 15.6, local_phase 21.6
  (avg 2.1), global_phase 231.3, all of it termination (avg 224.5): one rank sends 23.8 G of the global phase's
  1646 G volume (avg 134 M, 177x) and 4.6 M messages (avg 146 k); out-edges after load balancing max 61.5 M vs
  avg 9.1 M (6.7x)
- Published WDC 2012 results (all 256 nodes of LLNL Catalyst, 24 cores and 128 GB per node plus NVRAM; count 9.65 T
  everywhere, matches ours): HavoqGT (Pearce 2017) 808.7 s, needs >= 64 nodes; TriPoll 456.7 s "end-to-end" at 6144
  ranks (Table 2; Tom2D and TriC: N/A). Ours: 389.9 s at 256 SuperMUC nodes (12288 ranks), DiTriC config, without the
  86 s ParHIP read; 231 s of it is one rank's global-phase straggle
- Global-phase send volume, busiest rank / avg (existing runs): twitter 576 b = 0 / 0.25 / 0.99: 6.0 / 4.2 / 3.1x
  (wedge checks 9.5 / 8.1 / 15.2x); uk-2007-05 576: 106 / 66 / 20x (wedges 2.9 / 3.6 / 14.4x); hyperlink2012 12288
  b = 0.25: 177x (wedges 4.3x). Web graphs are send-bound on one rank, twitter wedge-bound. Next (user, 2026-12-09:
  algorithmic work while BriefKAsten details are settled; memory is enough at 12288 = the papers' 256 nodes): suite
  `uk-volume` (576, per-rank Caliper, b = 0 / 0.25) to confirm the slowest rank is the heaviest sender, then volume
  term in IDPD vs idea 1 on uk-2007-05 at 576; in parallel the hub rank's from_kagen (37 s on hyperlink, radix sort)
- uk-volume (576, per rank; b = 0 / 0.25: 16.7 / 14.1 s, counts equal): hypothesis only half right. Busy time in the
  global phase (global_phase - termination) median 2.0 s, max 9.6 / 9.2 s; correlation with send volume 0.25 / 0.32,
  with send_ns 0.80 / 0.74, handle_ns 0.52 / 0.56. Two kinds of slow ranks, about equally slow:
  (A) heavy senders (b0 rank 444: send volume 602 M vs median 4.4 M, 856 k messages, 30.7 M cut out-edges vs 0.5 M,
  818 k vertices; b0.25 rank 454: 329 M): send_ns 8-9 s, cheap per element (0.014-0.03 s per M);
  (B) ranks holding few (~250-1200) vertices of out-degree ~2800-3700 (b0 500/503/507/287/288, b0.25 220/240/322):
  median-sized volume, but handle_ns 3-8 s (median 0.7-1.3) and send_ns 3-6 s at 0.8 s per M with 2-5x the
  median buffer stalls. (B) points at the merge intersection against long local out-neighborhoods (cost ~ |N+(u)|
  per received message), (A) at a send-volume / cut-out-edge term. Fixing only one cuts the max busy little.
  Global phase ~13 s vs max busy 9.6 s: ~3.5 s of termination for everyone
- uk-intersection (576, b = 0.25, per rank): merge 13.4 s, hybrid 15.2 s, counts equal. Hypothesis for (B) REFUTED:
  under hybrid the B ranks (220, 224, 226, 239, 240, ...) stay on top, handle_ns 4.4-5.5 s as under merge (merge run
  reproduces uk-volume b0.25: busy max 9.21 rank 454). Likely why: their received neighborhoods average ~1200 elements
  (10-21 M volume in 9-14 k messages) against local out-neighborhoods of ~3000, so hybrid's rule picks merge anyway.
  The B ranks are consecutive (220-248, 320-322): a dense host region whose ranks exchange large neighborhoods with
  each other; their send_ns per element is 10x the heavy sender's with 3-5x the median buffer stalls, i.e. they
  likely stall on each other's credits while each is busy handling. Open: is their IDPD cost after the rebalancing
  high (load balancing can't split it) or low (IDPD mispredicts)? No counter for the cost after rebalancing or for
  the global phase's intersection work. CORRECTION: the global phase does count wedge_checks and
  intersection_size_global (my script did not print them). With them (merge run): the B ranks merge 1.9-2.3 G
  elements in the global phase (median 0.42 G) at a normal 2.5-3.5 ns per element (median 2.3), but only 0.1-0.25 G
  in the local phase (median 1.0 G). Intersection work max/avg: local 2.6, global 2.9, local + global 1.45 (b0: 2.25 /
  2.31 / 1.15) -> IDPD balances the sum, the phases split it unevenly, and the phases run one after the other.
  max(local) + max(busy) = 13.7 s vs max(local + busy) = 10.7 s (b0: 14.2 vs 11.8) of a 13.4 s run: overlapping the
  local phase with the global phase would save ~3 s. What remains is the heavy sender (rank 454: 9.1 s of sending,
  329 M elements) and ~2 s of termination. No new counters needed (the cost after rebalancing ~ local + global
  intersection elements, both measured)
- `--overlap-local-phase` (user: start with it, 2026-12-09): global_ids keeps the handle neighborhoods
  (to_global_ids(keep_handles), Graph::release_handles() after the global phase), the global phase runs the local
  phase between its send loop and the termination, polling every `--overlap-poll-work` intersected elements (default
  256). local_triangles / type3_triangles now counted per intersection (same values). Local (4 ranks, rmat21, b =
  0.25): counts and split identical, peak RSS unchanged (453-456 MiB); polling per vertex or every 1024 / 16384
  elements let the senders stall (buffer stalls +40-270 %, 23-33 s vs 19-21 s); every 64-256 elements: stalls as
  without, termination wait 3.0-3.5 -> 1.0-1.2 s, total +3-5 % (a balanced run has nothing to gain). 113 ctests (new:
  ditric-overlap, cetric-overlap (grid), ditric-legacy-overlap). Suite `uk-overlap` (off / on256 / on64, per rank)
- uk-overlap (576, b = 0.25): off 15.3 s, on256 16.5 s, on64 16.6 s, counts equal -> overlap does NOT pay here. The
  critical path is the heavy sender (rank 454): off local 1.3 s + global 10.8 s (send 10.6 s), on256 global 13.4 s
  (send 11.8 s, local 1.4 s inside): its local work is not hidden, and its sends get slower while the receivers are in
  their local phase (parked for credit 3.4 k -> 13.4 k, buffer stalls 3.5 M -> 4.3 M). The B ranks' handling is
  absorbed (median busy 2.4 -> 4.4 s incl. local), but nothing is gained while A sets the time. Flag stays, off. Rank
  454 sends 329 M elements in ~10.6 s (~31 M elements/s, ~250 MB/s): far below a link's bandwidth, with 3.5 M buffer
  stalls -> next question: is A bound by the queue's flow control / grid relay (config) or by its volume (algorithm)?
  Suite `uk-queue` (user: yes): grid / direct / direct no flow control / grid 32 slots + 32 credits / grid 32 KiB /
  direct 32 KiB + 32 slots
- uk-queue (576, b = 0.25; total / global phase / heavy sender's send_ns, s): grid 15.2 / 12.9 / 10.6; direct
  14.2 / 11.9 / 7.2; direct no flow control 14.3 / 12.0 / 5.4; grid 32 slots + 32 credits 15.7 / 13.4 / 10.9; grid
  32 KiB 16.8 / 14.5 / 9.3; direct 32 KiB + 32 slots 12.8 / 10.5 / 5.3. Counts equal; local phase 5.9 s max in all.
  The heavy sender is half queue-bound: direct (no relay) plus larger buffers / more slots, or no flow control,
  halves its send time (10.6 -> 5.3 s); on the grid no setting helps. But the global phase only drops 12.9 -> 10.5 s:
  with the sender at 5.3 s other ranks set it (likely the B ranks' handling, 5-8 s) -> the overlap may pay now.
  BriefKAsten defaults (4 KiB, 8 slots) are the user's area (being settled)
- uk-overlap-direct (576, direct, 32 KiB, 32 slots, b = 0.25): off 12.9 s, on 11.9 s (-8 %), counts equal. Off: the
  local phase (max 5.9 s, avg 2.1) delays the late ranks' sends; busy in the global phase median 0.3 s, max 5.8 s,
  global phase 10.6 s mostly termination wait. On: global phase 9.6 s, busy (incl. local) median 3.6, max 9.3 s (2.6x
  the median). Now set by ranks with local work AND sending / handling: 488 (local 4.1, send 3.0, handle 2.1), 483
  (4.1 / 2.6 / 2.1), 337 (local 6.2 incl. handling, handle 2.5), 540 (local 8.1 incl. 6.2 s handling). Remaining
  lever: balance local + handling + sending together (IDPD has no send term), plus ~3.5 s outside the two phases
  (load balancing 1.6, preprocessing 1.2, input_graph 0.4)
- `--primary-send-weight w` (user: go, 2026-12-09): IDPD + w d+(v) dest(v) (dest: ranks owning a cut out-neighbor,
  input distribution, no trimming; unsorted-safe via a last-seen mark per rank), in both the degree-bound precheck
  and the full cost; counter rank_send_cost. Unit test SendCosts, ctest ditric-send-weight, 121 ctests. Local (rmat21,
  4 ranks, threshold 0): counts equal, cost evaluation +0.05-0.08 s. Suite `uk-send-weight` (w 0 / 2 / 5 / 10 with
  direct 32 KiB 32 slots, b = 0.25, overlap on)
- uk-send-weight (576): w = 0 / 2 / 5 / 10: 12.0 / 12.9 / 12.4 / 13.3 s, counts equal -> no gain (spread ~ noise).
  rank_send_cost max/avg 11 at the input; after the split the slowest ranks barely change: busy max 9.4 / 9.5 s, median
  3.7 s, intersection (local + global) max/avg 1.45 / 1.46, send_ns max 4.4 / 4.6 s. The slowest ranks hold only
  1.0-1.4x the average intersection work: 488 / 483 send 25 M (10x the median, ~3 s, not moved by the term), 337 / 336
  merge at 5-5.5 ns per element (others ~3: 170-300 k vertices, 7-10 M out-edges, worse locality), 540 / 541 handle
  6 s for 1.4x the work. The rest is per-element cost variation that no count-based cost model captures. Stop tuning
  uk here: 15.2 s (grid, defaults) -> 12.0 s with direct 32 KiB 32 slots + overlap. Flag kept, off
- BriefKAsten: the KaCCv2 session's findings (PR niklas-uhl/BriefKAsten#48, stack #45-#48; element credits bound only
  the payload, so flat at large p can exhaust PSM2's receive descriptors; complete_all_sends must stay off; slots 16
  helped flat up to 1.3x). User, 2026-12-09: continue on the newest branch while KaCCv2's confirmation run takes days ->
  pinned 2acf82a (feat/buffer-credit-defaults); katric's defaults follow it (16 slots, window 16, buffer credits;
  `--credit-unit-elements` for v0.5.0's unit; ctest ditric-credit-elements). 121 + 2 ctests pass. Local (rmat21, 4
  ranks): 16.1-16.7 s with the old settings vs 17.0-17.1 s with the new ones (laptop, not representative). Suite
  `uk-queue-split` separates buffer size and slots (KaCCv2 session's suggestion)
- uk-queue-split (576, b = 0.25, overlap off, BriefKAsten #48; total / global / heavy sender's send_ns, s): direct 4 KiB
  8 slots w 8 element credits 12.04 / 9.71 / 4.75; direct #48 defaults (4 KiB, 16, w 16 buffers) 12.06 / 9.74 / 4.77;
  direct 4 KiB 32 slots 12.12 / 9.79 / 5.06; direct 32 KiB 16 slots 20.09 / 17.77 / 15.40; direct 32 KiB 32 slots
  13.92 / 11.52 / 9.19; grid #48 defaults 13.03 / 10.71 / 8.68. Counts equal. On #48 slots and credit unit make no
  difference with 4 KiB; 32 KiB buffers now hurt (send time 3x at 16 slots). The v0.5.0-like run is 12.0 s vs uk-queue's
  direct v0.5.0 default 14.2 s (same settings, other pin: likely #45's drain fix or run-to-run variance ~5 %, single
  runs). Direct 4 KiB on #48 = 12.0 s without overlap, the best so far (uk-queue's 32 KiB 32 slots on v0.5.0: 12.8).
  Buffer size stays 4 KiB
- Suite `queue-check` (user: yes): direct / direct + overlap / grid on #48 defaults, b = 0.25, R-MAT, RHG, twitter,
  uk-2007-05 at 576 and 3072
- queue-check 576 (direct / direct + overlap / grid, total s): R-MAT 11.73 / 11.80 / 14.22; RHG 0.35 / 0.33 / 0.32
  (too small to separate); twitter 22.83 / 23.39 / 23.84; uk-2007-05 12.11 / 11.27 / 13.09. Direct ahead of the grid
  everywhere (R-MAT 18 %, uk 7 %, twitter 4 %), as expected at small scale (user: the grid should only help at scale,
  so 576 does not decide the default). Overlap: -7 % on uk (phase split), +0.6 % R-MAT, +2.5 % twitter
- edge-weight-check 3072 (was in, overlooked): R-MAT 49.2 / 48.7 / 48.6 s, RHG 1.46 / 0.84 / 0.84 s for b = 0 / 0.25 /
  0.99; neither rebalances at 576 or 3072, so b has no effect there (RHG's 1.46 is run-to-run). With 576's twitter
  -47 % and uk -19 %: `--primary-edge-weight` default 0.25 (user, 2026-12-09); ctest ditric-cost-only keeps b = 0
  covered. Older suites pinned to b = 0 (user): `primary-edge-weight: 0` in every config of the 22 suites whose cost
  function can rebalance (not those with `none` only); the slot / credit default change (#48) is not pinned
- Caution: the local Release build until now inherited the dev preset's assertion level 30, under which
  TriangleCounter stores every triangle (24 B each); KaTric's local times and memory in this session's local runs
  before 18:11 were inflated by it (TriC / xxtric findings unaffected)
- Second look, wall time per run (s; TO = timeout, OOM = killed / bad_alloc), 144 | 576 cores:

  | | R-MAT | RHG | twitter | uk-2007-05 |
  |---|---|---|---|---|
  | KaTric | 13.0 / 20.5 | 4.6 / 4.9 | 125.5 / 52.5 | 52.4 / 31.1 |
  | KaTric contraction | 15.0 / 19.9 | 4.9 / 3.7 | 130.3 / 54.0 | 47.7 / 29.5 |
  | TriC plain | OOM / OOM | OOM / TO | OOM / OOM | OOM / OOM |
  | TriC buffered, hash2 (8000, 2^21) | TO | TO | TO | OOM / TO |
  | xxtric | TO | TO | TO | OOM |
  | HavoqGT | TO | 33.0 / 24.2 | TO | OOM |
  | LCC (trimmed) | 154 | 49.8 / 25.6 | TO | OOM |
  | TriPoll none | 21.4 | 9.9 / 11.0 | OOM | OOM |
  | TriPoll nlnr | 104 | 32.9 / 16.1 | OOM | OOM |
  | Tom2D | 8.7 | 6.6 / 9.8 | 31.1 | OOM |

  (576-core runs of xxtric, HavoqGT, LCC, TriPoll, Tom2D on R-MAT / twitter / uk pending.) TriC plain's "aborted" is
  `std::bad_alloc` too. GRAPE (ranks x 48 threads, 3 | 12 ranks): RHG 57.3 / 65.5 s (local vertex map 92.2 / abort),
  R-MAT 248 / TO, twitter and uk TO; KaTric's control at those rank counts: RHG 37.5 / 39.3, uk 274.5 at 12, else TO
- hyperlink-feasibility: 6144 cores killed (out of memory) ~20 s in, both configurations, after KaGen's input (3.56 B
  vertices, 224 B directed edges, largest rank 111 M edges = 3.0x avg, the hub); suspect the same redistribution

## Before building

- [x] Competitor stack reviewed and merged (PRs #2-#8)
- [x] Remove `include/katric/straggler_debug.h` and the compatibility options (`--global-synchronization`,
      `--algorithm patric|cetric-x`) (2026-12-08; old suites switched to `algorithm: katric` + `contraction`)
- [x] `variant` column in `eval/katric_eval.py`
- [ ] Suites `final-weak`, `final-real-world`, `final-ablation`, competitor suites
- [ ] Local smoke run with `--verify` for every algorithm; dry run of job count and core hours
- [ ] hyperlink2012 feasibility job (suite `hyperlink-feasibility` written; needs the cluster build)
