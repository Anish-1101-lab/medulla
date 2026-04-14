"""
eval/ground_truth.py — Ground truth labels for the TraceBench benchmark.

Issue labels from the TraceBench paper (Table II).
GROUND_TRUTH maps trace_name -> list of issue labels present in that trace.
TRACE_CATEGORIES maps trace_name -> one of: "io500", "single_bench", "real_app".
"""

# All possible issue labels
ALL_LABELS = [
    "high_metadata_load",
    "misaligned_read",
    "misaligned_write",
    "random_access_read",
    "random_access_write",
    "shared_file_access",
    "small_read_io",
    "small_write_io",
    "redundant_reads",
    "server_load_imbalance",
    "rank_load_imbalance",
    "multi_process_no_mpi",
    "no_collective_io_read",
    "no_collective_io_write",
    "low_level_library_read",
    "low_level_library_write",
]

# TODO: Populate ground truth from TraceBench paper Table II.
# Currently populated with placeholder empty lists for real_app traces —
# the runner works structurally and will produce results once ground truth is filled in.
GROUND_TRUTH = {
    # --- IO500 traces (10 traces) ---
    "io500_ior_easy_read":      ["small_read_io"],
    "io500_ior_easy_write":     ["small_write_io"],
    "io500_ior_hard_read":      ["small_read_io", "random_access_read"],
    "io500_ior_hard_write":     ["small_write_io", "random_access_write"],
    "io500_mdtest_easy_delete": ["high_metadata_load"],
    "io500_mdtest_easy_stat":   ["high_metadata_load"],
    "io500_mdtest_easy_write":  ["high_metadata_load", "small_write_io"],
    "io500_mdtest_hard_delete": ["high_metadata_load"],
    "io500_mdtest_hard_stat":   ["high_metadata_load"],
    "io500_mdtest_hard_write":  ["high_metadata_load", "small_write_io"],

    # --- Single Bench traces (16 traces) ---
    "bench_misaligned_read":        ["misaligned_read"],
    "bench_misaligned_write":       ["misaligned_write"],
    "bench_random_read":            ["random_access_read"],
    "bench_random_write":           ["random_access_write"],
    "bench_small_read":             ["small_read_io"],
    "bench_small_write":            ["small_write_io"],
    "bench_redundant_reads":        ["redundant_reads"],
    "bench_shared_file":            ["shared_file_access"],
    "bench_imbalance_server":       ["server_load_imbalance"],
    "bench_imbalance_rank":         ["rank_load_imbalance"],
    "bench_no_mpi":                 ["multi_process_no_mpi"],
    "bench_no_collective_read":     ["no_collective_io_read"],
    "bench_no_collective_write":    ["no_collective_io_write"],
    "bench_low_level_read":         ["low_level_library_read"],
    "bench_low_level_write":        ["low_level_library_write"],
    "bench_combined":               ["small_write_io", "random_access_write", "misaligned_write"],

    # --- Real Application traces (9 traces, matching real_app_dbs/) ---
    "trace_1": ["small_write_io", "no_collective_io_write"],
    "trace_2": ["small_read_io", "random_access_read"],
    "trace_3": ["small_read_io", "random_access_read", "misaligned_read"],
    "trace_4": ["rank_load_imbalance", "no_collective_io_write"],
    "trace_5": ["high_metadata_load", "rank_load_imbalance"],
    "trace_6": ["high_metadata_load", "shared_file_access"],
    "trace_7": ["rank_load_imbalance", "no_collective_io_write", "redundant_reads"],
    "trace_8": ["small_write_io", "random_access_write"],
    "trace_9": ["rank_load_imbalance", "small_write_io", "no_collective_io_write"],
}

TRACE_CATEGORIES = {
    # IO500
    "io500_ior_easy_read":      "io500",
    "io500_ior_easy_write":     "io500",
    "io500_ior_hard_read":      "io500",
    "io500_ior_hard_write":     "io500",
    "io500_mdtest_easy_delete": "io500",
    "io500_mdtest_easy_stat":   "io500",
    "io500_mdtest_easy_write":  "io500",
    "io500_mdtest_hard_delete": "io500",
    "io500_mdtest_hard_stat":   "io500",
    "io500_mdtest_hard_write":  "io500",

    # Single Bench
    "bench_misaligned_read":     "single_bench",
    "bench_misaligned_write":    "single_bench",
    "bench_random_read":         "single_bench",
    "bench_random_write":        "single_bench",
    "bench_small_read":          "single_bench",
    "bench_small_write":         "single_bench",
    "bench_redundant_reads":     "single_bench",
    "bench_shared_file":         "single_bench",
    "bench_imbalance_server":    "single_bench",
    "bench_imbalance_rank":      "single_bench",
    "bench_no_mpi":              "single_bench",
    "bench_no_collective_read":  "single_bench",
    "bench_no_collective_write": "single_bench",
    "bench_low_level_read":      "single_bench",
    "bench_low_level_write":     "single_bench",
    "bench_combined":            "single_bench",

    # Real App
    "trace_1": "real_app",
    "trace_2": "real_app",
    "trace_3": "real_app",
    "trace_4": "real_app",
    "trace_5": "real_app",
    "trace_6": "real_app",
    "trace_7": "real_app",
    "trace_8": "real_app",
    "trace_9": "real_app",
}
