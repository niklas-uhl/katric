include(GoogleTest)

# MPI tests: KaTestrophe::main initializes MPI and aggregates GoogleTest output across ranks. Rank counts above
# KATESTROPHE_MAX_CORES (set in extern/) are skipped.
add_executable(graph_datastructure_test graph_datastructure_test.cpp)
target_link_libraries(graph_datastructure_test PRIVATE KaTestrophe::main katric-lib katric_cxx_flags)
katestrophe_add_mpi_test(graph_datastructure_test CORES 2 4 8 16)

add_executable(load_balancing_test load_balancing_test.cpp)
target_link_libraries(load_balancing_test PRIVATE KaTestrophe::main katric-lib katric_cxx_flags)
katestrophe_add_mpi_test(load_balancing_test CORES 2 4 8 16)

add_executable(global_phase_test global_phase_test.cpp)
target_link_libraries(global_phase_test PRIVATE KaTestrophe::main katric-lib katric_cxx_flags)
katestrophe_add_mpi_test(global_phase_test CORES 2 4 8)

add_executable(orientation_test orientation_test.cpp)
target_link_libraries(orientation_test PRIVATE KaTestrophe::main katric-lib katric_cxx_flags)
katestrophe_add_mpi_test(orientation_test CORES 4)

# Sequential tests. The first launch of a freshly linked binary can take seconds on macOS (more than gtest's default
# discovery timeout of 5 s during a parallel build).
add_executable(intersection_test intersection_test.cpp)
target_link_libraries(intersection_test PRIVATE GTest::gmock GTest::gtest_main katric-lib katric_cxx_flags)
gtest_discover_tests(intersection_test DISCOVERY_TIMEOUT 60)

set_target_properties(
  graph_datastructure_test load_balancing_test global_phase_test orientation_test intersection_test PROPERTIES CXX_CLANG_TIDY "${KATRIC_CLANG_TIDY_COMMAND}")

# End-to-end tests: run katric on the example graphs with each algorithm configuration and check the triangle count
# (against the expected value here and, via --verify, against the sequential reference count).
if(TARGET katric)
  # Inputs as KaGen option strings ($<SEMICOLON>: a plain ; would split the CMake list). Files are read edge-balanced
  # (formerly read-edge-partitioned in the configs). rgg2d gives the same graph for 2 and 4 ranks; KaGen's GNM and RHG
  # graphs depend on the number of PEs.
  # link-farm: 240 vertices with one of two out-neighborhoods into a clique of 12
  set(example_graphs "triangle=1" "hiv=45" "com-amazon=667129" "link-farm=14540" "rgg2d=413610")
  foreach(graph triangle hiv com-amazon link-farm)
    set(kagen_${graph} "file$<SEMICOLON>filename=${PROJECT_SOURCE_DIR}/examples/${graph}.metis$<SEMICOLON>input_format=metis$<SEMICOLON>distribution=balance-edges")
  endforeach()
  set(kagen_rgg2d "rgg2d$<SEMICOLON>n=16384$<SEMICOLON>m=131072$<SEMICOLON>seed=7")
  # on 1 rank (square-p competitors) KaGen's rgg2d is a different graph; this is its reference count
  set(expected_rgg2d_1 416390)
  set(example_configs "cetric" "ditric" "ditric-grid" "ditric-dense-exchange" "cetric-grid-exchange"
      "ditric-trimming" "cetric-trimming" "ditric-legacy" "cetric-briefkasten-grid" "ditric-edge-weight"
      "ditric-overlap" "cetric-overlap" "ditric-legacy-overlap" "ditric-send-weight" "ditric-send-weight-tentative"
      "ditric-credit-elements" "ditric-cost-only" "ditric-hash-multi" "ditric-hash-multi-untrimmed" "cetric-hash-multi"
      "ditric-local-flags" "cetric-local-flags" "ditric-local-flags-overlap"
      "ditric-iod" "cetric-iod"
      "ditric-move-out-edges" "ditric-move-out-edges-untrimmed" "cetric-move-out-edges" "cetric-move-out-edges-new"
      "ditric-share" "ditric-share-untrimmed-grid" "ditric-share-legacy" "ditric-share-new" "cetric-share"
      "ditric-hot-targets" "ditric-hot-targets-untrimmed-grid" "ditric-hubs" "ditric-hubs-untrimmed-grid"
      "ditric-hubs-overlap" "ditric-hubs-move-out-edges" "ditric-hubs-iod" "ditric-hubs-no-cost" "ditric-hubs-all"
      "cetric-hubs" "cetric-hubs-all" "cetric-hubs-all-untrimmed-grid" "ditric-share-hubs"
      "ditric-hubs-words")
  set(args_cetric --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml)
  set(args_ditric --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml)
  set(args_ditric-grid --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --config
                       ${PROJECT_SOURCE_DIR}/configs/2d-grid.toml)
  set(args_ditric-dense-exchange --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --degree-exchange dense)
  set(args_cetric-grid-exchange --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --degree-exchange grid)
  set(args_ditric-trimming --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --message-trimming)
  set(args_cetric-trimming --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --message-trimming)
  # the legacy message queue (the default until 2026-11-25), kept for reproducing earlier results
  set(args_ditric-legacy --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --message-queue legacy)
  # small buffers: some messages are larger than a buffer
  set(args_cetric-briefkasten-grid --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --message-queue briefkasten
                                   --communication-policy grid --buffer-size 256)
  # always redistribute, split by cost and degrees (the default weight), and by the cost alone
  set(args_ditric-edge-weight --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IDPD
                              --rebalance-threshold 0 --primary-edge-weight 0.25)
  set(args_ditric-cost-only --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IDPD
                            --rebalance-threshold 0 --primary-edge-weight 0)
  # received messages hashed if several targets share them
  set(args_ditric-hash-multi --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --intersection-method hash-multi)
  set(args_ditric-hash-multi-untrimmed ${args_ditric-hash-multi} --no-message-trimming)
  set(args_cetric-hash-multi --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --intersection-method hash-multi)
  # the local phase with a flag array instead of merges
  set(args_ditric-local-flags --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --local-flags)
  set(args_cetric-local-flags --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --local-flags)
  set(args_ditric-local-flags-overlap ${args_ditric-local-flags} --overlap-local-phase)
  # always redistribute, by in-degree x out-degree
  set(args_ditric-iod --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IOD
                      --rebalance-threshold 0)
  set(args_cetric-iod --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --primary-cost-function IOD
                      --rebalance-threshold 0)
  # always redistribute, moving only the out-edges (CETRIC: and the in-neighbors), with and without message trimming
  set(args_ditric-move-out-edges --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IDPD
                                 --rebalance-threshold 0 --move-out-edges --local-flags)
  set(args_ditric-move-out-edges-untrimmed ${args_ditric-move-out-edges} --no-message-trimming)
  set(args_cetric-move-out-edges --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --primary-cost-function IDPD
                                 --rebalance-threshold 0 --move-out-edges)
  set(args_cetric-move-out-edges-new --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --primary-cost-function IOD
                                     --rebalance-threshold 0 --move-out-edges --local-flags
                                     --intersection-method hash-multi)
  # equal neighborhoods sent once (small buffers: groups split over several messages)
  set(args_ditric-share --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --share-neighborhoods --buffer-size 256
                        --share-min-neighbors 10)
  set(args_ditric-share-untrimmed-grid ${args_ditric-share} --no-message-trimming --communication-policy grid)
  set(args_ditric-share-legacy --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --share-neighborhoods --message-queue
                               legacy)
  set(args_ditric-share-new --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --share-neighborhoods
                            --primary-cost-function IOD --rebalance-threshold 0 --move-out-edges --local-flags
                            --intersection-method hash-multi)
  set(args_cetric-share ${args_cetric-move-out-edges-new} --share-neighborhoods)
  # replicated targets: every rank at or above half the average load offers pairs; the hubs of highest in-degree (the last
  # config with a budget that fits every vertex: all remote intersections run at the senders)
  set(args_ditric-hot-targets --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --replicate-hot-targets 0.5
                              --hot-target-min-in 1)
  set(args_ditric-hot-targets-untrimmed-grid ${args_ditric-hot-targets} --no-message-trimming --communication-policy
                                             grid --intersection-method hash_multi)
  set(args_ditric-hubs --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --hot-target-selection hubs)
  set(args_ditric-hubs-untrimmed-grid ${args_ditric-hubs} --no-message-trimming --communication-policy grid
                                      --intersection-method hash_multi)
  set(args_ditric-hubs-overlap ${args_ditric-hubs} --overlap-local-phase)
  set(args_ditric-hubs-move-out-edges ${args_ditric-hubs} --primary-cost-function IDPD --rebalance-threshold 0
                                      --move-out-edges --local-flags)
  set(args_cetric-hubs ${args_cetric-move-out-edges-new} --hot-target-selection hubs)
  set(args_cetric-hubs-all ${args_cetric-hubs} --hub-budget 100)
  set(args_cetric-hubs-all-untrimmed-grid --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --hot-target-selection hubs
                                          --hub-budget 100 --no-message-trimming --communication-policy grid)
  # IOD charges the hubs' work to their in-neighbors; without a cost function, preprocessing gathers the hubs
  set(args_ditric-hubs-iod ${args_ditric-hubs} --primary-cost-function IOD --rebalance-threshold 0 --move-out-edges
                           --local-flags --intersection-method hash-multi)
  set(args_ditric-hubs-no-cost ${args_ditric-hubs} --primary-cost-function none)
  set(args_ditric-hubs-all ${args_ditric-hubs} --hub-budget 100)
  set(args_ditric-hubs-words ${args_ditric-hubs} --hub-budget-words 64)
  set(args_ditric-share-hubs ${args_ditric-share-new} --hot-target-selection hubs)
  # BriefKAsten's credits counted in elements (v0.5.0's unit) instead of buffers, small buffers
  set(args_ditric-credit-elements --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --credit-unit-elements
                                  --buffer-size 256)
  # always redistribute, by IDPD plus the send term
  set(args_ditric-send-weight --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IDPD
                              --rebalance-threshold 0 --primary-send-weight 5)
  # with IOD, the tentative split and moved out-edges
  set(args_ditric-send-weight-tentative --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --primary-cost-function IOD
                                        --rebalance-threshold 0 --move-out-edges --primary-send-weight 5
                                        --tentative-send-split)
  # the local phase inside the global phase (BriefKAsten direct / grid, legacy queue)
  set(args_ditric-overlap --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --overlap-local-phase)
  set(args_cetric-overlap --config ${PROJECT_SOURCE_DIR}/configs/cetric.toml --overlap-local-phase
                          --communication-policy grid)
  set(args_ditric-legacy-overlap --config ${PROJECT_SOURCE_DIR}/configs/ditric.toml --message-queue legacy
                                 --overlap-local-phase)
  # competitors (notes/competitors.md), each only if compiled in. Their tests get a timeout of their own, so that a
  # competitor that hangs (TriC's buffered variants did on tiny inputs) fails fast instead of after ctest's 1500 s.
  # The slowest so far takes ~75 s in a Debug build (com-amazon, tric hash2 with sparse ranges, 2 ranks, ctest -j4).
  set(KATRIC_COMPETITOR_TEST_TIMEOUT 180 CACHE STRING "Timeout in seconds of each competitor ctest")
  set(competitor_configs "")
  if(KATRIC_COMPETITOR_TRIC)
    foreach(variant plain buffered hash2 inrecv)
      list(APPEND example_configs tric-${variant})
      list(APPEND competitor_configs tric-${variant})
      set(args_tric-${variant} --algorithm tric --tric-variant ${variant} --iterations 2)
    endforeach()
    foreach(variant buffered hash2)
      list(APPEND example_configs tric-${variant}-sparse-ranges)
      list(APPEND competitor_configs tric-${variant}-sparse-ranges)
      set(args_tric-${variant}-sparse-ranges --algorithm tric --tric-variant ${variant} --tric-sparse-ranges
                                             --iterations 2)
    endforeach()
  endif()
  if(KATRIC_COMPETITOR_LCC)
    # --lcc-cache-size has no effect without --lcc-apply-cache-size (notes/competitors.md, LCC: findings)
    list(APPEND example_configs lcc lcc-degree-reduction lcc-trim-memory lcc-apply-cache-size
         lcc-mixed-hash)
    list(APPEND competitor_configs lcc lcc-degree-reduction lcc-trim-memory lcc-apply-cache-size
         lcc-mixed-hash)
    set(args_lcc --algorithm lcc --lcc-cache-size 67108864 --iterations 2)
    set(args_lcc-degree-reduction --algorithm lcc --lcc-cache-size 67108864 --lcc-degree-reduction --iterations 2)
    # with degree reduction: that path holds the left-out allreduce
    set(args_lcc-apply-cache-size --algorithm lcc --lcc-cache-size 67108864 --lcc-apply-cache-size --iterations 2)
    set(args_lcc-trim-memory --algorithm lcc --lcc-cache-size 67108864 --lcc-trim-memory --lcc-degree-reduction
                             --iterations 2)
    set(args_lcc-mixed-hash --algorithm lcc --lcc-cache-size 67108864 --lcc-mixed-hash --iterations 2)
  endif()
  if(KATRIC_COMPETITOR_XXTRIC)
    list(APPEND example_configs xxtric xxtric-buffer-size xxtric-sparse-ranges)
    list(APPEND competitor_configs xxtric xxtric-buffer-size xxtric-sparse-ranges)
    set(args_xxtric --algorithm xxtric --iterations 2)
    set(args_xxtric-buffer-size --algorithm xxtric --xxtric-buffer-size 8000 --iterations 2)
    set(args_xxtric-sparse-ranges --algorithm xxtric --xxtric-buffer-size 8000 --xxtric-sparse-ranges --iterations 2)
  endif()
  if(KATRIC_COMPETITOR_HAVOQGT)
    list(APPEND example_configs havoqgt havoqgt-stats)
    list(APPEND competitor_configs havoqgt havoqgt-stats)
    set(args_havoqgt --algorithm havoqgt --iterations 2)
    set(args_havoqgt-stats --algorithm havoqgt --havoqgt-stats)
  endif()
  if(KATRIC_COMPETITOR_TRIPOLL)
    list(APPEND example_configs tripoll-push-only tripoll-push-pull tripoll-nlnr)
    list(APPEND competitor_configs tripoll-push-only tripoll-push-pull tripoll-nlnr)
    set(args_tripoll-push-only --algorithm tripoll --tripoll-variant push-only --iterations 2)
    set(args_tripoll-push-pull --algorithm tripoll --tripoll-variant push-pull --iterations 2)
    set(args_tripoll-nlnr --algorithm tripoll --tripoll-routing nlnr)
  endif()
  if(KATRIC_COMPETITOR_TOM2D)
    list(APPEND example_configs tom2d)
    list(APPEND competitor_configs tom2d)
    set(args_tom2d --algorithm tom2d --iterations 2)
    set(ranks_tom2d 1 4) # square p only
  endif()
  if(KATRIC_COMPETITOR_GRAPE)
    list(APPEND example_configs grape grape-global-count grape-local-vertex-map grape-lazy-pool)
    list(APPEND competitor_configs grape grape-global-count grape-local-vertex-map grape-lazy-pool)
    set(args_grape --algorithm grape --grape-threads 1 --iterations 2)
    set(args_grape-global-count --algorithm grape --grape-threads 1 --grape-global-count --iterations 2)
    set(args_grape-local-vertex-map --algorithm grape --grape-threads 1 --grape-local-vertex-map)
    # 2 threads: the global count's per-thread sums
    set(args_grape-lazy-pool --algorithm grape --grape-threads 2 --grape-lazy-pool --grape-global-count --iterations 2)
  endif()
  # the hybrid configuration (configs/hybrid.toml, --num-threads > 1) is disabled until the hybrid path is re-ported
  # (notes/refactoring-plan.md)
  foreach(entry IN LISTS example_graphs)
    string(REPLACE "=" ";" entry "${entry}")
    list(GET entry 0 graph)
    list(GET entry 1 expected)
    foreach(config IN LISTS example_configs)
      # rank counts: 2 and 4, unless the config sets its own (ranks_<config>)
      set(config_ranks 2 4)
      if(DEFINED ranks_${config})
        set(config_ranks ${ranks_${config}})
      endif()
      foreach(ranks IN LISTS config_ranks)
        if(KATESTROPHE_MAX_CORES AND ranks GREATER KATESTROPHE_MAX_CORES)
          continue()
        endif()
        set(expected_here ${expected})
        if(DEFINED expected_${graph}_${ranks})
          set(expected_here ${expected_${graph}_${ranks}})
        endif()
        set(command ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${KATESTROPHE_MPIEXEC_OVERSUBSCRIBE_FLAG}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:katric> --verify ${args_${config}})
        add_test(NAME katric.${graph}.${config}.${ranks}cores
                 COMMAND ${CMAKE_COMMAND} "-DCOMMAND=${command}" "-DKAGEN_OPTION_STRING=${kagen_${graph}}"
                         -DEXPECTED=${expected_here} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_triangle_count.cmake)
        if(config IN_LIST competitor_configs)
          set_tests_properties(katric.${graph}.${config}.${ranks}cores PROPERTIES TIMEOUT
                                                                                 ${KATRIC_COMPETITOR_TEST_TIMEOUT})
          # one OpenMP thread per rank (LCC's kernel uses OpenMP); the ranks already use the cores
          set_tests_properties(katric.${graph}.${config}.${ranks}cores PROPERTIES ENVIRONMENT OMP_NUM_THREADS=1)
        endif()
      endforeach()
    endforeach()
  endforeach()
endif()
