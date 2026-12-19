"""Check output schema, sample ownership, order, ID independence and cache equivalence."""
import argparse
import csv
import numpy as np
import json
from pathlib import Path

from main import Search
from temporal import split_order, ordered_search


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def check_timings(folder, queries):
    """Recompute every published warm statistic from individual timed calls."""
    summary = read(folder/'benchmark.json')
    with (folder/'timings.csv').open(encoding='utf8') as source:
        rows = list(csv.DictReader(source))
    for mode in ('uncached', 'cached'):
        trial = summary[mode]
        data = [row for row in rows if row['mode'] == mode]
        assert len(data) == trial['calls'] == 5*len(queries)
        assert [(int(row['pass']), row['query_id']) for row in data] == [
            (n, str(q['id'])) for n in range(1, 6) for q in queries]
        ms = np.array([int(row['elapsed_ns']) for row in data])/1e6
        assert np.all(ms > 0)
        np.testing.assert_allclose(np.percentile(ms, [50, 95]),
                                   [trial['median_ms'], trial['p95_ms']])
    assert summary['uncached']['timed_hits'] == 0


def verify(args):
    engine = Search(args.index)
    queries = read(args.queries)
    answers = read(args.answers)
    known = {(v, round(t, 6)) for v, t in engine.rows}
    for n, (q, a) in enumerate(zip(queries, answers, strict=True)):
        assert a['id'] == q['id'] and engine.answer(q) == a
        if a['status'] == 'NOT_FOUND':
            assert set(a) == {'id','status'}
        else:
            assert a['status'] == 'FOUND' and (a['video_id'],a['time_s']) in known
            clause = split_order(q['text'])
            if clause:
                i, _, peaks = ordered_search(engine, clause)
                video, t = engine.rows[i]
                assert (video, round(t,6)) == (a['video_id'],a['time_s'])
                for ref in peaks:
                    other, anchor = engine.rows[ref]
                    assert video == other
                    assert (t < anchor if clause[1] == 'before' else t > anchor)
        # Change the ID only. No ID-specific behavior or cached answer should leak.
        new_id = f'example-{n}'
        assert engine.answer(dict(q, id=new_id)) == dict(a, id=new_id)
        # Reuse the very same ID with different text across iterations.
        assert engine.answer(dict(q, id='same')) == dict(a, id='same')
    if args.reports:
        check_timings(args.reports, queries)
        assert read(args.reports/'uncached.json') == read(args.reports/'cached.json') == answers
    print(f'Verified {len(queries)} answers and changed IDs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, default=Path('index'))
    p.add_argument('--queries', type=Path, default=Path('queries.json'))
    p.add_argument('--answers', type=Path, default=Path('answers.json'))
    p.add_argument('--reports', type=Path)
    verify(p.parse_args())
