"""Matched CPU benchmark. Each trial is a clean Python process, with weights on disk."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns


def worker(args):
    from main import Search
    import numpy as np

    queries = json.loads(args.queries.read_text(encoding='utf8'))
    if not queries:
        raise ValueError('Benchmark requires at least one query')
    engine = Search(args.index, cache_size=args.capacity)
    first = engine.answer(queries[0])
    # The parent measures interpreter launch through receipt of the first answer.
    print(json.dumps(first), flush=True)
    answers = [first] + [engine.answer(q) for q in queries[1:]]
    print('complete', flush=True)
    # One additional complete warm-up pass. No answer lookup in the timed path.
    warm = [engine.answer(q) for q in queries]
    if warm != answers:
        raise RuntimeError('Warm-up answers changed')
    initial = engine.embed.cache_info()
    rows = []
    for repeat in range(1, 6):
        for q, expected in zip(queries, answers):
            start = perf_counter_ns()
            actual = engine.answer(q)
            ns = perf_counter_ns() - start
            if actual != expected:
                raise RuntimeError(f"Unstable answer for {q['id']}")
            rows.append([repeat, q['id'], ns])
    info = engine.embed.cache_info()
    ms = np.array([r[-1] for r in rows]) / 1e6
    print(json.dumps(dict(answers=answers, rows=rows, median_ms=float(np.median(ms)),
                          p95_ms=float(np.percentile(ms, 95)), calls=len(rows),
                          timed_hits=info.hits-initial.hits, timed_misses=info.misses-initial.misses,
                          entries=info.currsize, capacity=args.capacity)))


def run(args, capacity):
    cmd = [sys.executable, __file__, '--index', str(args.index), '--queries',
           str(args.queries), '--capacity', str(capacity)]
    start = perf_counter_ns()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        first = proc.stdout.readline()
        cold = perf_counter_ns() - start
        complete = proc.stdout.readline().strip()
        batch = perf_counter_ns() - start
        result = proc.stdout.read()
        if proc.wait() or not first or complete != 'complete':
            raise RuntimeError('Benchmark worker failed')
    stats = json.loads(result)
    stats.update(cold_first_ms=cold/1e6, cold_list_ms=batch/1e6)
    return stats


def benchmark(args):
    # Prevent BLAS thread scheduling from dominating small matrix operations.
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    reference = None
    with (args.out/'timings.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['mode', 'pass', 'query_id', 'elapsed_ns'])
        for label, n in [('uncached', 0), ('cached', 256)]:
            stats = run(args, n)
            answers = stats.pop('answers')
            if reference is not None and answers != reference:
                raise RuntimeError('Cache changed the outputs')
            reference = answers
            (args.out/f'{label}.json').write_text(json.dumps(answers, indent=2)+'\n', encoding='utf8')
            writer.writerows([label, *row] for row in stats.pop('rows'))
            summary[label] = stats
    data = json.dumps(summary, indent=2)
    (args.out/'benchmark.json').write_text(data+'\n', encoding='utf8')
    print(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=Path('index'))
    parser.add_argument('--queries', type=Path, default=Path('queries.json'))
    parser.add_argument('--out', type=Path, default=Path('reports'))
    parser.add_argument('--capacity', type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.capacity is None:
        benchmark(options)
    else:
        worker(options)
