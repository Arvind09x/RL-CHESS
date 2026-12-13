"""Summarize complete pairs only. No production decision from sampled evidence."""
from math import ceil
from statistics import median

from chess_rl.evaluation.matches import digest
from chess_rl.selfplay import _write
from scripts.ppo2_light_inputs import read


def summarize(records, best, baseline="prepared"):
    pairs = {}
    failed = set()
    for row in records.values():
        if not row["ok"]:
            failed.add(row["label"])
        elif row["stage"] != "screen":
            pairs.setdefault(row["label"], []).append(row)
    valid = bool(best and best in pairs and baseline in pairs and not failed.intersection((best, baseline)))
    summary = {}
    if valid:
        for name in (baseline, best):
            rows = pairs[name]
            times = [r["seconds"] for r in rows]
            summary[name] = dict(median=median(times), minimum=min(times), maximum=max(times),
                                 cold=median(r["passes"][0]["seconds"] for r in rows),
                                 warm=median(r["passes"][1]["seconds"] for r in rows))
    result = "Invalid comparison"
    if valid:
        a, b = summary[baseline], summary[best]
        if a["maximum"] < b["minimum"]:
            result = f"{baseline.capitalize()} was faster in this sample"
        elif b["maximum"] < a["minimum"]:
            result = f"{best} was faster in this sample"
        else:
            result = "Timing ranges overlap"
    return valid, summary, result


def diagnostic_lines(output, config):
    path = output / "diagnostics.json"
    if not path.exists():
        return ["", "Network and profiler diagnostics pending."]
    data = read(path)
    if data["config"] != digest(config):
        raise ValueError("diagnostic results belong to a different screen")
    lines = ["", "## Network only", "",
             "Resident journal inputs, both heads, two warmups. Synchronized medians. Replay stays at 16 rows.",
             "", "| Rows | Forward ms | Backward ms | Combined ms | F rows/s | B rows/s | F+B rows/s | Peak GiB |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["rows"]:
        values = [f"{row[key][part] * scale:.2f}" for key, scale in (("seconds", 1000), ("rows_per_second", 1))
                  for part in ("forward", "backward", "combined")]
        peak = "—" if row["allocated"] is None else f"{row['allocated']/2**30:.2f}"
        lines.append(f"| {row['rows']} | " + " | ".join(values) + f" | {peak} |")
    if data["profiles"]:
        lines += ["", "## Instrumented replay", "",
                  f"One separate {data['moves']}-move update per trace, including Adam. "
                  "API durations are host time. Gaps between device activities include profiler overhead "
                  "and exclude overlapping kernels and copies. See diagnostics.json for offsets and counts."]
    for label, profile in data["profiles"].items():
        count, us = profile["calls"], profile["cpu_us"]
        lines += ["", f"### {label}", "",
                  f"{count.get('kernel', 0)} kernels. {count.get('launch', 0)} launches "
                  f"({us.get('launch', 0)/1000:.2f} ms), {count.get('synchronize', 0)} synchronization calls "
                  f"({us.get('synchronize', 0)/1000:.2f} ms), {count.get('aten::_local_scalar_dense', 0)} scalar reads.",
                  f"Forward and backward host ranges {us.get('ppo2.forward', 0)/1000:.2f} and "
                  f"{us.get('ppo2.backward', 0)/1000:.2f} ms. "
                  f"Device gaps {profile['gap_us']/1000:.2f} ms of {profile['span_us']/1000:.2f} ms. "
                  f"Trace [open]({profile['trace']})."]
        for name, key in (("CPU", "self_cpu_time_total"), ("CUDA", "self_device_time_total")):
            top = ", ".join(f"`{op['name']}` {op['us']/1000:.2f} ms" for op in profile[key][:5])
            lines.append(f"- Highest {name} self times include {top or 'no recorded operators'}.")
    return lines


def report(root, output, manifest, config, records, best, price):
    baseline = config.get("baseline", "prepared")
    valid, stats, result = summarize(records, best, baseline)
    n = len(config["sample"]["selected"])
    moves, elapsed = manifest["moves"], manifest["collection_seconds"]
    limits = config["limits"]
    real = len(manifest["games"]) == 48
    size = sum((root / p).stat().st_size for p in manifest["files"])
    lines = ["# PPO-2 sampled benchmark", "", f"**{result}. Keep current/prepared pending full validation.**",
             "", f"{config['device']}, {len(manifest['games'])} {'standard starts' if real else 'endgames'}, "
             f"{moves} moves, {n} sampled twice, 16 rows. "
             f"{limits['workers']} workers, prefetch {limits['prefetch']}, {limits['cache_bytes'] >> 20} MiB cache.",
             f"Measured {manifest['collector']} collection "
             + (f"{elapsed:.3f} s." if elapsed is not None else "time unavailable after resume.")
             + f" Other schedule unmeasured here. Journals {size:,} bytes.",
             "", "## Paired repeats", "",
             "| Trainer | Median s | Range s | Cold pass s | Warm pass s |",
             "|---|---:|---:|---:|---:|"]
    projections = {}
    for name, s in stats.items():
        lines.append(f"| {name} | {s['median']:.3f} | {s['minimum']:.3f}–{s['maximum']:.3f} | "
                     f"{s['cold']:.3f} | {s['warm']:.3f} |")
        if real and elapsed is not None:
            replay = moves / n * s["median"]
            total = elapsed + replay
            projections[name] = dict(sample_scaled_seconds=replay, rollout_seconds=total,
                                     ten_hours=total / 360, ten_cost=None if price is None else total / 360 * price)
    lines.extend(["", "## Raw timings", "", "Screen rows select the challenger and are excluded from medians.",
                  "", "| Trial | s | moves/s | Hits | Evictions | Peak cache MiB | Frozen error | Max gradient Δ |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for key, r in records.items():
        if not r["ok"]:
            lines.append(f"| {key} | FAILED {r['error']} | — | — | — | — | — | — |")
            continue
        timing = r["passes"][-1]["timing"]
        peak = timing.get("cache_peak_bytes")
        checked = r["verification"]
        lines.append(f"| {key} | {r['seconds']:.3f} | {r['moves_per_second']:.2f} | "
                     f"{timing['cache_hits']} | {timing['cache_evictions']} | "
                     f"{round(peak / 2**20, 3) if peak is not None else '—'} | "
                     f"{checked[0]['metrics']['max_abs_ratio_deviation']:.2g} | "
                     f"{max(p['max_abs_gradient_difference'] for p in checked):.2g} |")
    if "replay_source" in config:
        lines += ["", "## Compressed-4 comparisons", "",
                  "Single clean screens. The sync option batches validation and transfers. The tables option shares relative Q/K/V.",
                  "", "| Variant | Two updates s | Peak allocated GiB | Peak reserved GiB | Median GPU use |",
                  "|---|---:|---:|---:|---:|"]
        for r in records.values():
            if r["stage"] == "screen" and r["ok"]:
                memory = ["—" if r[k] is None else f"{r[k] / 2**30:.2f}" for k in ("allocated", "reserved")]
                use = f"{median(r['gpu_utilization']):g}%" if r["gpu_utilization"] else "—"
                lines.append(f"| {r['label']} | {r['seconds']:.3f} | {memory[0]} | {memory[1]} | {use} |")
        if valid and real and config["device"] == "cuda:0":
            seconds = stats[best]["median"]
            lines += ["", f"Paired speedup over {baseline} {stats[baseline]['median']/seconds:.2f}×. "
                      f"Challenger median {seconds:.2f} s against 30–40 s target and 22.8 s stretch goal."]
    lines += ["", "## Screen profiles", "",
              "Seconds across both instrumented updates. Preparation and exposed wait are cold-pass values. "
              "Worker time may overlap replay. Prepared runs synchronously.",
              "", "| Trainer | Prep | Wait | Replay | Backward | Adam |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in records.values():
        if r["stage"] == "screen" and r["ok"]:
            t = r["passes"][0]["timing"]
            prep = t.get("preparation_worker_seconds", t.get("preparation_seconds"))
            wait = t.get("preparation_wait_seconds", prep)
            spans = [sum(s["profile"][k + "_seconds"] for s in r["verification"])
                     for k in ("replay", "backward", "adam")]
            lines.append(f"| {r['label']} | {prep:.3f} | {wait:.3f} | "
                         + " | ".join(f"{v:.3f}" for v in spans) + " |")

    def peak(key):
        values = [row[key] for row in records.values() if row["ok"] and row[key] is not None]
        return f"{max(values) / 2**20:.1f} MiB" if values else "unavailable"

    usage = [v for row in records.values() if row["ok"] for v in row["gpu_utilization"] or []]
    utilization = f"{median(usage):g}% median" if usage else "unavailable"
    lines += ["", f"Peak owner RSS {peak('process_peak_rss')}, process tree {peak('tree_rss')}. "
              f"VRAM allocated {peak('allocated')}, reserved {peak('reserved')}. GPU utilization {utilization}.",
              "", "## Costs and limits", ""]
    for name, row in records.items():
        if not row["ok"]:
            lines.append(f"- {name} failed. {row['detail'][:400]}")
        elif row["stage"] == "screen":
            prepared = (row["verification"][0]["profile"]["payload_bytes"] if row["label"] == "prepared"
                        else row["passes"][0]["timing"]["prepared_bytes"])
            lines.append(f"- {row['label']} estimated {prepared * moves / n / 2**20:.2f} MiB for {moves} moves.")
    lines += ["", "Working sets extrapolate sampled plan bytes, excluding journals and in-flight buffers. "
              "Prepared counts payload only. Sizes above the sample length use one partial group.", ""]
    for name, p in projections.items():
        lines.append(f"- {name} sampled training scaled to {moves} moves takes {p['sample_scaled_seconds']:.1f} s. "
                     f"With collection, {p['rollout_seconds']:.1f} s per rollout, {p['ten_hours']:.2f} h for ten."
                     + (f" Estimated cost {p['ten_cost']:.2f} at {price:g}/h." if price is not None else ""))
    if not projections:
        lines.append("No production projection from fixtures, incomplete pairs or interrupted collection.")
    lines += ["", f"Checkpoint overhead unmeasured and excluded ({2 * ceil(moves / 128)} writes for this move count). "
              "The four-hour goal allows 1,440 s per rollout. Linear scaling repeats pool startup and "
              "assumes fixed game lengths and sample cache hit rates. Full-rollout evictions can erase warm gains.",
              "", "Times include pool startup and shutdown. Verification, loading, journal checks and checkpointing "
              "are excluded. Profiles include instrumentation. JSON null and — mean unavailable. "
              "Linux tree RSS is sampled and can double-count shared pages. GPU utilization is device-wide.",
              "", "Both sampled updates checked in the screen against serial decisions, losses, clipping, "
              "gradients, parameters and Adam state. Frozen limit 1e-6, tensor atol 1e-6 and rtol 1e-5. "
              "Repeats recheck losses and counts. Full acceptance remains pending.", ""]
    if "replay_source" in config:
        lines.extend(diagnostic_lines(output, config))
    _write(output / "results.json", dict(config=config, stats=stats, best=best if valid else None,
           conclusion=result, projections=projections, journal_bytes=size, collection_seconds=elapsed,
           collection=manifest["collector"], mean_rows=manifest["mean_rows"],
           collection_moves_per_second=manifest["moves_per_second"], trials=records, hourly_rate=price), replace=True)
    (output / "summary.md").write_text("\n".join(lines))
    print(output / "summary.md", result)
    return valid


def report_264(output, manifest, config, records, gate):
    """Three clean two-update trials. Phase timings come only from verified warmup."""
    rows = list(records.values())
    if len(rows) != 3 or not all(r["ok"] for r in rows) or not gate["passed"]:
        raise ValueError("three passing trials and short acceptance required")
    seconds = [r["seconds"] for r in rows]
    typical = median(seconds)
    rating = next((label for cutoff, label in ((20, "Excellent"), (25, "Target range"), (30, "Very good"),
                                               (40, "Acceptable")) if typical <= cutoff),
                  "Investigate remaining bottlenecks")
    checked = rows[0]["verification"]
    phases = {key: sum(s["profile"][key] for s in checked)
              for key in ("replay_seconds", "backward_seconds", "adam_seconds")}
    timings = [p["timing"] for r in rows for p in r["passes"]]
    groups = [g for t in timings for g in t["microbatches"]]
    calls = sum(t["search_calls"] for t in timings)
    cache = {key: median(r["passes"][-1]["timing"][key] for r in rows)
             for key in ("cache_hits", "cache_misses", "cache_evictions", "cache_peak_bytes",
                         "preparation_wait_seconds", "preparation_worker_seconds")}
    usage = [v for r in rows for v in r["gpu_utilization"] or []]
    peaks = {k: max((r[k] for r in rows if r[k] is not None), default=None)
             for k in ("allocated", "reserved", "tree_rss", "process_peak_rss")}
    stats = dict(median=typical, minimum=min(seconds), maximum=max(seconds), assessment=rating,
                 cold=median(r["passes"][0]["seconds"] for r in rows),
                 warm=median(r["passes"][1]["seconds"] for r in rows),
                 instrumented=phases, cache=cache, peaks_bytes=peaks, gpu_percent=median(usage) if usage else None,
                 calls_per_microbatch=calls / len(groups), max_calls=max(len(g["fills"]) for g in groups),
                 total_search_calls=calls, total_padding=sum(t["padding_rows"] for t in timings),
                 total_outcome_calls=sum(t["outcome_calls"] for t in timings))
    info = manifest["inference"]
    latency = info["latency_ms"]
    elapsed, moves = manifest["collection_seconds"], manifest["moves"]
    collection = {k: manifest[k] for k in ("collection_seconds", "moves", "games_per_hour", "moves_per_second",
                                            "inference", "resumed", "elapsed_seconds")}
    price, projections = 2.82, {}
    lines = ["# PPO-2 · 264 rows", "", f"**{rating}** for the sampled updates. Full acceptance pending.",
             "", "## Collection", ""]
    if elapsed is not None:
        lines.append(f"48 games, {moves:,} moves in {elapsed:.3f} s. {manifest['games_per_hour']:.2f} games/h, "
                     f"{manifest['moves_per_second']:.2f} moves/s.")
    else:
        lines.append(f"48 games, {moves:,} moves. Resumed collection. Statistics cover the last invocation only.")
    lines += [f"12 workers × 4 slots. Dispatch at 16, mean {manifest['mean_rows']:.2f} requests per 264-row call. "
              f"{info['network_calls']:,} calls, {info['requests']:,} requests, {info['padding_rows']:,} padding rows. "
              f"Tail from game 32 to 48 took {info['tail_seconds']:.3f} s.",
              "Dispatch counts by reason " + ", ".join(f"{k} {v}" for k, v in info["dispatches"].items()) + "."]
    if latency:
        lines.append(f"Owner latency in ms including transfers and validation averaged {latency['mean']:.3f}, "
                     f"median {latency['median']:.3f}, p95 {latency['p95']:.3f}.")
    def gib(key):
        return "unavailable" if peaks[key] is None else f"{peaks[key] / 2**30:.2f} GiB"

    utilization = f"{stats['gpu_percent']:g}%" if usage else "unavailable"
    lines += ["", "## Compressed replay · four moves per group", "",
              f"Three pairs of 128-move updates took {', '.join(f'{v:.3f}' for v in seconds)} s. "
              f"Median **{typical:.3f} s**, range {min(seconds):.3f}–{max(seconds):.3f} s. "
              f"Median cold update {stats['cold']:.3f} s, warm {stats['warm']:.3f} s.",
              f"Verified warmup only, including instrumentation and checks. Forward and replay "
              f"{phases['replay_seconds']:.3f} s, backward {phases['backward_seconds']:.3f} s, "
              f"Adam {phases['adam_seconds']:.3f} s.",
              f"Clean pairs averaged {stats['calls_per_microbatch']:.3f} search calls per group, "
              f"maximum {stats['max_calls']}. Across all three, {calls} calls, {stats['total_padding']:,} "
              f"padding rows and {stats['total_outcome_calls']} separate outcome forwards.",
              f"Median pair preparation wait {cache['preparation_wait_seconds']:.3f} s. "
              f"Cache peak {cache['cache_peak_bytes']/2**20:.2f} MiB, {cache['cache_hits']} hits, "
              f"{cache['cache_misses']} misses, {cache['cache_evictions']} evictions.",
              f"Median sampled GPU use {utilization}. Peak VRAM allocated {gib('allocated')}, reserved {gib('reserved')}. "
              f"Peak owner RSS {gib('process_peak_rss')}, sampled process tree RSS {gib('tree_rss')}.",
              "", "## Numerical checks", "",
              "Short deterministic collection and exact optimizer recovery passed. Both sampled steps passed "
              "serial checks of root visits, ordered conditionals, PPO and outcome losses, clipping, gradients, "
              "updated parameters, Adam moments and steps.",
              f"Frozen error {checked[0]['metrics']['max_abs_ratio_deviation']:.3g} (limit 1e-6). "
              f"Maximum gradient difference {max(s['max_abs_gradient_difference'] for s in checked):.3g} "
              f"over {checked[0]['parameter_tensors']} tensors per step. Tensor atol 1e-6, rtol 1e-5.",
              "", "## Runtime and cost at $2.82/h", ""]
    if elapsed is not None:
        training = moves / 128 * typical
        total = elapsed + training
        projections = dict(training_seconds=training, rollout_seconds=total, rollout_hours=total / 3600,
                           rollout_cost=total / 3600 * price, ten_hours=total / 360, ten_cost=total / 360 * price,
                           within_four_hours=total <= 1440)
        lines += [f"48 games with {training:.1f} s of scaled training plus collection take "
                  f"{total:.1f} s ({total/3600:.3f} h), ${projections['rollout_cost']:.2f}.",
                  f"480 games take **{total/360:.3f} h**, ${projections['ten_cost']:.2f}. "
                  + ("Within" if total <= 1440 else "Above") + " the four-hour budget before overhead."]
    else:
        lines.append("No continuous collection time. Projection withheld.")
    lines += ["", "Linear scaling repeats worker startup and assumes similar game lengths and cache hit rates. "
              "It excludes setup, journal audits, verification, checkpoint publication, recovery and evaluation. "
              "Worker time overlaps training. Sampling can miss peaks and tree RSS can count shared memory twice.", ""]
    _write(output / "results.json", dict(config=config, collection=collection, stats=stats, trials=records,
           short_acceptance=gate, hourly_rate=price, projections=projections), replace=True)
    (output / "summary.md").write_text("\n".join(lines))
    print(output / "summary.md")
