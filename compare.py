"""Compare frozen stage 3 predictions with stage 4, including temporal references."""
import argparse
import csv
from pathlib import Path

from main import Search
from verify import read


def compare(args):
    model = Search(args.index)
    with args.out.open('w', newline='', encoding='utf8') as file:
        w = csv.writer(file, lineterminator='\n')
        w.writerow(['id','old_status','old_clip','old_s','status','clip','time_s','evidence'])
        for q, old, new in zip(read(args.queries), read(args.baseline), read(args.answers), strict=True):
            result, reason = model.evaluate(q)
            assert result == new and old['id'] == q['id']
            w.writerow([q['id'], old['status'], old.get('video_id',''), old.get('time_s',''),
                        new['status'], new.get('video_id',''), new.get('time_s',''), reason])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, default=Path('index'))
    p.add_argument('--queries', type=Path, default=Path('queries.json'))
    p.add_argument('--baseline', type=Path, default=Path('baseline.json'))
    p.add_argument('--answers', type=Path, default=Path('answers.json'))
    p.add_argument('--out', type=Path, default=Path('reports/comparison.csv'))
    compare(p.parse_args())
