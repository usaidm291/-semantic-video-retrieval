"""Cross-check saved results on identical frames and export paired ranking evidence."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from main import Search


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def ranking(scores):
    order = np.argsort(-scores, kind='stable')
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order)+1)
    return order, ranks


def check(rows, q, scores, order, answer):
    i = order[0]
    video, t = rows[i]
    assert answer['id'] == q['id'] and answer['status'] == 'FOUND'
    assert video == answer['video_id'] and abs(t-answer['time_s']) < 1e-6
    assert abs(scores[i]-answer['score']) < 1e-5, (q['id'], answer, scores[i])


def verify(args):
    model = Search(args.index)
    assert len(model.rows) == len(model.matrix)
    assert len(model.local) == len(model.parents)
    assert model.parents.min() >= 0 and model.parents.max() < len(model.rows)
    for matrix in [model.matrix, model.local]:
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    if args.frozen:
        assert model.rows == read(args.frozen/'metadata.json')['frames']
        np.testing.assert_allclose(model.matrix, np.load(args.frozen/'frames.npy'), atol=1e-6)
    queries, frozen, updated = map(read, [args.queries, args.baseline, args.answers])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['id', 'video_id', 'time_s', 'old_rank', 'old_score',
                         'new_rank', 'new_score'])
        for q, a, b in zip(queries, frozen, updated, strict=True):
            old = model.scores(q['text'], baseline=True)
            new = model.scores(q['text'])
            oi, ro = ranking(old)
            ni, rn = ranking(new)
            check(model.rows, q, old, oi, a)
            check(model.rows, q, new, ni, b)
            # Union of both shortlists. Each physical frame appears once per query.
            for i in dict.fromkeys([*oi[:3], *ni[:3]]):
                writer.writerow([q['id'], *model.rows[i], ro[i], f'{old[i]:.6f}',
                                 rn[i], f'{new[i]:.6f}'])
    print(f'Checked {len(queries)} paired results across {len(model.rows)} frames.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=Path('index'))
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--queries', type=Path, default=Path('queries.json'))
    parser.add_argument('--baseline', type=Path, default=Path('baseline.json'))
    parser.add_argument('--answers', type=Path, default=Path('answers.json'))
    parser.add_argument('--out', type=Path, default=Path('reports/ranks.csv'))
    verify(parser.parse_args())
