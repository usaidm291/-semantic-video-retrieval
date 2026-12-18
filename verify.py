"""Check the frozen and final outputs without using evaluation labels for search."""
import argparse
import json
from pathlib import Path
import numpy as np
from main import Search


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def verify(folder):
    m = Search(folder)
    for vectors in (m.matrix, m.local):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert m.colors.shape == (len(m.rows), 7)
    for q, old, new in zip(read('queries.json'), read('baseline.json'),
                           read('answers.json'), strict=True):
        scores = m.scores(q['text'])
        idx = int(scores.argmax())
        v, t = m.rows[idx]
        assert q['id'] == old['id'] == new['id']
        assert v == old['video_id'] and abs(t - old['time_s']) < 1e-6
        assert abs(scores[idx]-old['score']) < 1e-5
        assert m.answer(q) == new
        if new['status'] == 'NOT_FOUND':
            assert set(new) == {'id', 'status'}
        else:
            assert new['status'] == 'FOUND'
    print('Frozen rankings and final output verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=Path('index'))
    verify(parser.parse_args().index)
