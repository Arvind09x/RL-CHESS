"""Check the older one-row pilot without changing journals or running Adam."""
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from chess_rl.runtime import configure
from chess_rl.search.ppo import conditional_log_prob
from chess_rl.search.prepared_ppo import prepare_move
from chess_rl.search.vector_ppo import evaluate_tree, network, prepare_vector
from chess_rl.selfplay_campaign import _sha256
from chess_rl.training.checkpoints import load_inference
from scripts.benchmark_search_ppo_replay import DECISIONS, R1_SHA, TOLERANCE, load_samples


def serial(trace, plan, p, v):
    priors = p.split(list(map(len, plan.legal_ids)))
    sums = [[p.new_zeros(())] * len(row) for row in priors]
    counts = torch.tensor(list(plan.counts), dtype=torch.double)
    current = []
    for path, leaf in zip(plan.paths, plan.leaves, strict=True):
        for node, edge, offset, scale in path:
            n = counts[offset:offset + len(sums[node])]
            current.append(conditional_log_prob(priors[node], sums[node], n, scale, edge, trace.config, trace.beta))
        value = v[leaf] if isinstance(leaf, int) else leaf
        for node, edge, _, _ in reversed(path):
            value = -value
            sums[node][edge] = sums[node][edge] + value
    return torch.stack(current)


def main():
    configure("cpu")
    path = Path("runs/train/r1-mix/update-002303.pt")
    if _sha256(path) != R1_SHA:
        raise ValueError("pilot checkpoint mismatch")
    model = load_inference(path).model
    samples, _ = load_samples(Path("runs/train/search-ppo-m3a"))
    inputs = []
    for sample in samples:
        trace = sample.trace
        plan = prepare_vector(trace)
        with torch.no_grad():
            p, v = network(model, plan.decode(), plan.legal_ids, 1, False)
        inputs.append((sample, prepare_move(trace), plan, p.requires_grad_(), v.requires_grad_()))

    def run(vector, delta=0.):
        for sample, old, plan, p, v in inputs:
            trace = sample.trace
            logp = (evaluate_tree(trace, plan, p, v + delta).log_probs if vector
                    else serial(trace, old, p, v + delta))
            ratios = (logp - torch.from_numpy(plan.old)).exp()
            a = sample.advantage
            loss = -torch.minimum(a * ratios, a * ratios.clamp(.8, 1.2)).sum() / 128
            yield (logp.detach(), ratios.detach(), loss.detach(), *torch.autograd.grad(loss, (p, v)))

    worst = 0.
    for delta in (0., .03):
        total = 0
        for expected, actual in zip(run(False, delta), run(True, delta), strict=True):
            torch.testing.assert_close(actual, expected, **TOLERANCE)
            if not delta:
                worst = max(worst, float((actual[1] - 1).abs().max()))
            total += actual[1].numel()
        if total != DECISIONS or not worst <= 1e-6:
            raise ValueError((total, worst))
    print("decisions", total, "worst frozen ratio error", worst)
    for vector in (False, True):
        trials = []
        for _ in range(5):
            start = perf_counter()
            list(run(vector))
            trials.append(perf_counter() - start)
        print("vector", vector, "median seconds", median(trials))


if __name__ == "__main__":
    main()
