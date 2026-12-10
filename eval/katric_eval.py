"""Load katric experiment output into polars DataFrames.

Every run writes <run>.cali (spot profile with the region times and the Adiak run metadata) and <run>.counters.json
(counters per region, which spot cannot hold) into the output/ directory of a kaval experiment directory. Thicket
reads the profiles; this module flattens them into three tables, joined on `run` (<experiment directory>/<the run's
file name without extension>, so the same suite run on several machines can be loaded together):

  runs      one row per run: every CLI option (Adiak's `config.<option>`, under its option name; null where a
            run does not have it), `triangles`,
            `ranks`, `threads`, `cores`, `variant` (DiTriC / CETRIC / pre-CETRIC, from --contraction or the old
            --algorithm; a competitor's name and variant, e.g. "TriC (plain)"), `graph` and the KaGen options
            split into `kagen.<key>` columns, `git_commit`, `launchdate`, `cluster` (Adiak's cluster name, e.g. hkn = HoreKa, ircs = SuperMUC-NG), `dir` (the
            experiment directory), and how the binary was built (`build.type`, `build.compiler`, `build.cxx_flags`,
            `build.cxx_definitions`, e.g. KASSERT_ASSERTION_LEVEL; missing before 2026-11-13)
  timers    one row per run, iteration and region: `iteration` (null outside the iterations, e.g. `input`),
            `region` (path below the iteration, e.g. "total/local_phase"), and spot's metrics in seconds:
            `min`, `max`, `avg` (across ranks), `total` (sum over ranks), `*_exc` (exclusive), `calls_max`
  counters  one row per run, iteration, region and counter: `counter`, `min`, `max`, `sum` (across ranks)

The run time of an iteration is the maximum across ranks of the region "total", so a scaling plot is

    r = load("eval/data/supermuc/paper-weak-scaling_26_11_12")
    t = r.timers.filter(region="total").join(r.runs, on="run")
    t.group_by("graph", "variant", "communication-policy", "cores").agg(pl.col("max").mean())

`stages(r.timers)` splits each iteration into preprocessing and counting, the same for KaTric and the competitors.

altair takes these DataFrames directly (see the marimo notebook eval/explore.py). `load_thicket` gives the Thicket
itself, e.g. for its tree view.
"""

import argparse
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import polars as pl

# spot's metric columns as hatchet names them
METRICS = {
    "Min time/rank": "min",
    "Max time/rank": "max",
    "Avg time/rank": "avg",
    "Total time": "total",
    "Min time/rank (exc)": "min_exc",
    "Max time/rank (exc)": "max_exc",
    "Avg time/rank (exc)": "avg_exc",
    "Total time (exc)": "total_exc",
    "Calls/rank (max)": "calls_max",
}

# Adiak values that are not CLI options but worth a column
METADATA = {"triangles": "triangles", "jobsize": "ranks", "git_commit": "git_commit", "launchdate": "launchdate",
            "cluster": "cluster"}


@dataclass
class Results:
    runs: pl.DataFrame
    timers: pl.DataFrame
    counters: pl.DataFrame


def profiles(dirs):
    """The non-empty .cali files of experiment directories (kaval's <suite>_<date>, or their output/ directory)."""
    files = []
    for d in map(Path, dirs):
        out = d / "output" if (d / "output").is_dir() else d
        found = sorted(f for f in out.glob("*.cali") if f.stat().st_size > 0)  # killed runs leave empty files
        if not found:
            warnings.warn(f"{d}: no .cali files")
        files += found
    return files


def load_thicket(dirs):
    import thicket

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # hatchet's pandas concat
        return thicket.Thicket.from_caliperreader([str(f) for f in profiles(dirs)], disable_tqdm=True)


def split_path(path):
    """'0/total/local_phase' -> (0, 'total/local_phase'); '0' -> (0, 'iteration'); 'input' -> (None, 'input')."""
    first, _, rest = path.partition("/")
    if first.isdigit():
        return int(first), rest or "iteration"
    return None, path


def kagen_options(option_string):
    """'type=rgg2d;n=1024;permute' -> {'type': 'rgg2d', 'n': '1024', 'permute': 'true'} (values stay strings)."""
    options = {}
    for part in filter(None, option_string.split(";")):
        key, sep, value = part.partition("=")
        options[key] = value if sep else "true"
    if "type" not in options and options:  # KaGen also takes the type as the first, bare element
        first = option_string.split(";")[0]
        if "=" not in first:
            options.pop(first)
            options["type"] = first
    return options


def graph_label(options, cores):
    """The file name for file inputs, else type(log2 n, log2 m) per core, as kaval's N and M (plus gamma for rhg),
    so the instances of a weak-scaling series get the same label."""
    if options.get("type") == "file":
        return Path(options.get("filename", "?")).name.split(".")[0]

    def per_core(key):
        if key not in options:
            return None
        x = int(options[key]) / cores
        e = math.log2(x)
        return str(int(e)) if e.is_integer() else f"{x:g}"

    args = [a for a in (per_core("n"), per_core("m")) if a is not None]
    if "gamma" in options:
        args.append(f"gamma={options['gamma']}")
    if options.get("permute") in ("1", "true"):
        args.append("permuted")
    return f"{options.get('type', '?')}({','.join(args)})"


def _option_str(value):
    """An option's value as a string; whole numbers without ".0", as pandas makes an integer option a float when
    some runs do not have it (e.g. 16384.0 for --buffer-size when loading runs from before it)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _runs(tk, run_of_profile, dir_of_profile):
    meta = tk.metadata.reset_index()
    columns = {"profile": meta["profile"]}
    # reversed: Thicket gives Adiak's values in reverse order of recording, and katric records the options in the
    # order the CLI declares them (by topic), which labels and tables then keep
    for name in reversed(meta.columns):
        if name.startswith("config."):  # null for options a run does not have (added or removed since)
            columns[name.removeprefix("config.")] = meta[name].map(_option_str, na_action="ignore")
        elif name in METADATA:
            columns[METADATA[name]] = meta[name]
        elif name.startswith("build."):  # build type, compiler, flags and definitions
            columns[name] = meta[name].astype(str)
    runs = pl.DataFrame(columns).with_columns(
        pl.col("profile").replace_strict(run_of_profile).alias("run"),
        pl.col("profile").replace_strict(dir_of_profile).alias("dir"),
        pl.col("num-threads").cast(pl.Int64).alias("threads"),
    )
    runs = runs.with_columns((pl.col("ranks") * pl.col("threads")).alias("cores"))
    for option in ("iterations", "num-threads"):
        runs = runs.with_columns(pl.col(option).cast(pl.Int64))
    kagen = [kagen_options(s) for s in runs["kagen_option_string"]]
    keys = sorted({k for options in kagen for k in options})
    runs = runs.with_columns(
        pl.Series("graph", [graph_label(o, c) for o, c in zip(kagen, runs["cores"])]),
        *[pl.Series(f"kagen.{k}", [o.get(k) for o in kagen]) for k in keys],
    )
    return runs.with_columns(_variant(runs)).drop("profile")


# --algorithm before the rename of 2026-11-19, in results recorded before; the binary rejects these names since 2026-12-08
ALGORITHMS = {"patric": "DiTriC", "cetric-x": "CETRIC", "cetric_x": "CETRIC", "cetric": "pre-CETRIC"}


# Competitors (--algorithm <name>, notes/competitors.md) and the option that picks their variant, if any
COMPETITORS = {
    "tric": ("TriC", "tric-variant"),
    "xxtric": ("xxtric", None),
    "havoqgt": ("HavoqGT", None),
    "lcc": ("LCC", None),
    "tripoll": ("TriPoll", "tripoll-variant"),
    "tom2d": ("Tom2D", None),
    "grape": ("GRAPE", None),
}


def _variant(runs):
    """`variant`: DiTriC, CETRIC (--contraction) or pre-CETRIC (only before the rename), from either spelling; for a
    competitor its name and variant, e.g. "TriC (plain)"."""
    names = [None] * len(runs)
    if "algorithm" in runs.columns:
        names = [ALGORITHMS.get(a) for a in runs["algorithm"]]
        for i, algorithm in enumerate(runs["algorithm"]):
            if algorithm in COMPETITORS:
                name, option = COMPETITORS[algorithm]
                names[i] = f"{name} ({runs[option][i]})" if option in runs.columns else name
    if "contraction" in runs.columns:
        names = [n or ("CETRIC" if c in ("true", "1") else "DiTriC") for n, c in zip(names, runs["contraction"])]
    return pl.Series("variant", names, dtype=pl.String)


def _timers(tk, run_of_profile):
    df = tk.dataframe.reset_index()
    df = df[df["Max time/rank"].notna()]  # hatchet adds rows for regions a run does not have
    paths = ["/".join(str(n.frame["name"]) for n in node.path()) for node in df["node"]]
    split = [split_path(p) for p in paths]
    timers = pl.DataFrame(
        {
            "run": [run_of_profile[p] for p in df["profile"]],
            "iteration": pl.Series([i for i, _ in split], dtype=pl.Int64),
            "region": [r for _, r in split],
            **{short: df[name].to_numpy() for name, short in METRICS.items() if name in df},
        }
    )
    return timers


def _experiment_dir(f):
    """The kaval experiment directory of a profile (output/ files live one level below it)."""
    f = Path(f)
    return f.parent.parent if f.parent.name == "output" else f.parent


def _run_id(f):
    return f"{_experiment_dir(f)}/{Path(f).stem}"


def _counters(files):
    rows = []
    for f in files:
        counters = f.with_suffix(".counters.json")
        if not counters.exists():
            continue
        with open(counters) as file:
            records = json.load(file)["records"]
        for r in records:
            iteration, region = split_path(r.get("path") or "")
            rows.append({"run": _run_id(f), "iteration": iteration, "region": region, "counter": r["counter.name"],
                         "min": r["min"], "max": r["max"], "sum": r["sum"]})
    schema = {"run": pl.String, "iteration": pl.Int64, "region": pl.String, "counter": pl.String,
              "min": pl.Int64, "max": pl.Int64, "sum": pl.Int64}
    return pl.DataFrame(rows, schema=schema)


def load(*dirs):
    """Runs, timers and counters of the given experiment directories (see the module docstring)."""
    files = profiles(dirs)
    if not files:
        raise ValueError(f"no profiles in {dirs}")
    tk = load_thicket(dirs)
    file_of_profile = {p: Path(f) for p, f in tk.profile_mapping.items()}
    run_of_profile = {p: _run_id(f) for p, f in file_of_profile.items()}
    dir_of_profile = {p: str(_experiment_dir(f)) for p, f in file_of_profile.items()}
    if len(set(run_of_profile.values())) != len(run_of_profile):
        raise ValueError("a profile was loaded twice; pass each experiment directory once")
    return Results(_runs(tk, run_of_profile, dir_of_profile), _timers(tk, run_of_profile), _counters(files))


def config_options(runs, within_dirs=False):
    """The CLI options that differ between the runs, i.e. what distinguishes the configurations (not the input or the
    number of ranks and threads). With `within_dirs`, only options that differ within at least one experiment
    directory: options that are constant per directory but differ between them (e.g. `iterations` of two suites) are
    ignored, so the same configuration run by several suites gets the same label."""
    other = {"run", "dir", "graph", "launchdate", "caliper-output", "triangles", "ranks", "threads", "num-threads",
             "cores", "git_commit", "cluster", "kagen_option_string"}
    options = [c for c in runs.columns if c not in other and not c.startswith(("kagen.", "build."))]
    if within_dirs:
        varying = runs.group_by("dir").agg(pl.col(options).n_unique()).select(pl.col(options).max())
        return [c for c in options if varying[c][0] > 1]
    return [c for c in options if runs[c].n_unique() > 1]


def config_label(options):
    """Expression for a configuration's label from `options` (e.g. `config_options(runs)`): the variant, then
    ` [option=value]` per option, in the given order, left out where a run does not have the option, e.g.
    "CETRIC [communication-policy=grid] [message-queue=briefkasten] [buffer-size=16384]". The variant replaces
    `contraction` and `algorithm`."""
    options = [o for o in options if o not in ("variant", "contraction", "algorithm")]
    parts = [pl.concat_str(pl.lit(f" [{o}="), pl.col(o), pl.lit("]")) for o in options]  # null where missing
    return pl.concat_str(pl.col("variant"), *parts, ignore_nulls=True)


# The regions directly below "total" that are preprocessing (building the algorithm's data structure from its native
# input); every other region below "total" is counting. A competitor's adapter has exactly the regions
# "preprocessing" and "counting" (notes/competitors.md, decision 2). KaTric's own "preprocessing" region is only part
# of it: the input graph (global ids to handles, ghosts) and the load balancing come before it.
PREPROCESSING_REGIONS = {"preprocessing", "input_graph", "primary_load_balancing"}


def stages(timers):
    """The time of each iteration split into `stage` "preprocessing", "counting" and "other" (the exclusive time of
    "total": the barrier after the run and whatever an algorithm does outside its regions, e.g. freeing its data),
    the same for KaTric and the competitors. One row per run, iteration and stage with `max` and `avg`: the sum of
    the regions' maxima (averages) across ranks. The maxima of different regions may come from different ranks, so a
    stage's `max` can exceed what the slowest rank spent in it, and the stages' `max` can add up to more than that of
    "total" (by up to 1.8x on SuperMUC). `avg` adds up to that of "total": use it for a breakdown."""
    below_total = (
        timers.filter(pl.col("iteration").is_not_null() & pl.col("region").str.count_matches("/").eq(1)
                      & pl.col("region").str.starts_with("total/"))
        .with_columns(
            pl.when(pl.col("region").str.strip_prefix("total/").is_in(PREPROCESSING_REGIONS))
            .then(pl.lit("preprocessing"))
            .otherwise(pl.lit("counting"))
            .alias("stage"))
        .select("run", "iteration", "stage", "max", "avg")
    )
    other = (
        timers.filter(pl.col("iteration").is_not_null() & (pl.col("region") == "total"))
        .select("run", "iteration", pl.lit("other").alias("stage"), pl.col("max_exc").alias("max"),
                pl.col("avg_exc").alias("avg"))
    )
    return (pl.concat([below_total, other])
            .group_by("run", "iteration", "stage")
            .agg(pl.col("max").sum(), pl.col("avg").sum())
            .sort("run", "iteration", "stage"))


def check_counts(runs):
    """Every run's triangle count next to KaTric's (`reference`, null if the suite has no KaTric run there) on the same
    graph: same experiment directory, KaGen option string and number of ranks (a generated graph can depend on the
    number of ranks that generate it, so a 1-rank-per-node competitor needs a KaTric run at its rank count). `ok` is
    null without a reference. Only the last iteration's count is stored (Adiak `triangles`); runs that crashed or
    timed out have no profile and are missing here. KaTric itself is checked by --verify in the smoke suite and the
    ctests."""
    key = ["dir", "kagen_option_string", "ranks"]
    reference = (runs.filter(pl.col("algorithm").fill_null("katric") == "katric")
                 .group_by(key).agg(pl.col("triangles").unique().alias("reference")))
    if (reference["reference"].list.len() > 1).any():
        raise ValueError("KaTric runs disagree on the same graph")
    reference = reference.with_columns(pl.col("reference").list.first())
    return (runs.join(reference, on=key, how="left")
            .with_columns((pl.col("triangles") == pl.col("reference")).alias("ok"))
            .select("dir", "graph", "ranks", "threads", "variant", "triangles", "reference", "ok", "run")
            .sort("dir", "graph", "ranks", "variant"))


_RUN_NAME = re.compile(r"(?P<suite>.+?)-in(?P<input>\d+_.+)-r(?P<ranks>\d+)-t(?P<threads>\d+)-c(?P<config>\d+)-s\d+")


def _log_segments(log):
    """{run name: its lines} of a kaval job log (`[LOG] Starting <run>` ... `[LOG] Finished <run> in <s> seconds`)."""
    segments, current = {}, None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("[LOG] Starting "):
            current = line.removeprefix("[LOG] Starting ").strip()
            segments[current] = []
        elif current is not None:
            segments[current].append(line)
    return segments


def _status(lines):
    """A run's status and wall time from its log lines."""
    wall = None
    for line in lines:
        if m := re.match(r"\[LOG\] Finished \S+ in ([\d.]+) seconds", line):
            wall = float(m[1])
    text = "\n".join(lines)
    if "I_MPI_JOB_TIMEOUT" in text or "exceeds --max-iteration-time" in text:
        return "timeout", wall
    if m := re.search(r"KILLED BY SIGNAL: (\d+)", text):
        return {"9": "killed (out of memory?)", "6": "aborted", "11": "segfault"}.get(m[1], f"signal {m[1]}"), wall
    if wall is None:
        return "unfinished", wall  # job ended (wall time) or still running when pulled
    iterations = [re.search(r"iteration (\d+)/(\d+):", line) for line in lines]
    if any(m and m[1] == m[2] for m in iterations):
        return "ok", wall
    return "error", wall


def run_status(*dirs):
    """One row per run that a job file of these kaval experiment directories lists: `status` from the job logs (ok,
    timeout = the per-run limit `limit` in seconds or --max-iteration-time, killed (out of memory?) = SIGKILL, aborted = SIGABRT e.g.
    bad_alloc, segfault, unfinished = no end in the log (job wall time, or still running when pulled), error = ended
    without its last iteration, not started = in no log), `wall` (seconds, start-up included). Failed runs have no
    profile, so this is where they show up. Packed jobs keep job files and logs in the pack's directory
    (<pack-name>_<date>), the runs' config.json in the suite's (<suite>_<date>), so pass both, or a directory holding
    them (e.g. eval/data/supermuc). A run submitted several times (a rerun, possibly under another pack name) counts
    from its newest job file only, with the logs of that job's directory: until they are pulled it is "not started".
    The labels (`options`) come from the suite's config.json, which a rerun on the same day overwrites, so they fit
    only the newest submission."""
    roots = []
    for d in map(Path, dirs):
        is_experiment = (d / "jobfiles").is_dir() or (d / "output").is_dir()
        roots += [d] if is_experiment else sorted(p for p in d.iterdir() if p.is_dir())
    submission, configs = {}, {}  # run name -> (job file mtime, date, limit, the job directory's log segments)
    for d in roots:
        date = re.search(r"_(\d\d_\d\d_\d\d)$", d.name)
        segments, log_of = {}, {}
        for log in (d / "output").glob("*-log.txt"):
            for name, lines in _log_segments(log).items():
                segments[name], log_of[name] = lines, str(log)
        for job in (f for f in (d / "jobfiles").rglob("*") if f.is_file()):
            mtime, name = job.stat().st_mtime, None
            for line in job.read_text(errors="replace").splitlines():
                if m := re.match(r'echo "\[LOG\] Starting (\S+)"', line):
                    name = m[1]
                    if name not in submission or submission[name]["mtime"] <= mtime:
                        submission[name] = {"mtime": mtime, "date": date[1] if date else None, "limit": None,
                                            "lines": segments.get(name), "log": log_of.get(name)}
                    else:
                        name = None  # an older submission of this run
                elif name and (m := re.search(r"I_MPI_JOB_TIMEOUT=(\d+)", line)):
                    submission[name]["limit"] = int(m[1])
        if (d / "output" / "config.json").is_file():
            configs[d.name] = json.loads((d / "output" / "config.json").read_text())
    rows = []
    for name, sub in submission.items():
        m = _RUN_NAME.fullmatch(name)
        if m is None:
            continue
        config = configs.get(f"{m['suite']}_{sub['date']}", [])
        options = config[int(m["config"])] if int(m["config"]) < len(config) else {}
        status, wall = _status(sub["lines"]) if sub["lines"] is not None else ("not started", None)
        rows.append({"suite": m["suite"], "input": m["input"], "ranks": int(m["ranks"]), "threads": int(m["threads"]),
                     "config": int(m["config"]),
                     "options": " ".join(f"{k}={v}" for k, v in options.items() if k != "idx"),
                     "status": status, "wall": wall, "limit": sub["limit"], "log": sub["log"],
                     "name": name})
    return pl.DataFrame(rows, infer_schema_length=None).sort("suite", "input", "ranks", "config")


def main():
    ap = argparse.ArgumentParser(description="Mean of the per-iteration run time (maximum of the region 'total' "
                                 "across ranks) per input, configuration and core count.")
    ap.add_argument("dirs", nargs="+", help="kaval experiment directories (<suite>_<date>)")
    ap.add_argument("--counts", action="store_true",
                    help="instead: each run's triangle count against KaTric's on the same graph (check_counts)")
    ap.add_argument("--status", action="store_true",
                    help="instead: every run of the job files and how it ended, failures listed (run_status)")
    args = ap.parse_args()
    if args.status:
        status = run_status(*args.dirs)
        with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, fmt_str_lengths=70):
            print(status.group_by("suite", "status").len().sort("suite", "status"))
            print(status.filter(pl.col("status") != "ok").drop("name", "suite"))
        return
    r = load(*args.dirs)
    if args.counts:
        with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=60):
            print(check_counts(r.runs).drop("run"))
        return
    machine = ["cluster"] if r.runs["cluster"].n_unique() > 1 else []
    keys = [*machine, "graph", *config_options(r.runs), "ranks", "threads"]
    summary = (
        r.timers.filter(region="total")
        .join(r.runs, on="run")
        .group_by(keys)
        .agg(pl.col("max").mean().alias("time"), pl.col("max").min().alias("time_min"),
             pl.len().alias("iterations"), pl.col("triangles").first())
        .sort(keys)
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(summary)


if __name__ == "__main__":
    sys.exit(main())
