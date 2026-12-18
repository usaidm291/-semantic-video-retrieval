"""Audit the presence decision separately from visible frame accuracy."""
import argparse
import csv
from pathlib import Path
from collections import Counter
from main import Search
from verify import read


def compare(folder):
    model = Search(folder)
    totals = Counter()
    with open('reports/review.csv', encoding='utf8') as labels, open(
            'reports/decisions.csv', 'w', newline='', encoding='utf8') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['id','split','expected','old_video','old_seconds','old_score',
                         'new_status','new_video','new_seconds','new_score','decision','evidence'])
        for q, old, new, label in zip(read('queries.json'), read('baseline.json'),
                                      read('answers.json'), csv.DictReader(labels), strict=True):
            assert q['id'] == old['id'] == new['id'] == label['id']
            result, reason = model.evaluate(q)
            assert result == new
            for name, answer in [('old',old), ('new',new)]:
                totals[label['split'],name,label['expected'],answer['status']] += 1
            writer.writerow([q['id'],label['split'],label['expected'],old['video_id'],
                             old['time_s'],old['score'],new['status'],new.get('video_id',''),
                             new.get('time_s',''),new.get('score',''),reason or 'retained',
                             label['evidence']])
    for key in sorted(totals):
        print(*key, totals[key])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=Path('index'))
    compare(parser.parse_args().index)
