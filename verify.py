"""Independent checks of saved results and a changed-ID retrieval test."""
import json
from pathlib import Path
import numpy as np
from main import Search

engine = Search(Path('index'))
queries = json.loads(Path('queries.json').read_text())
answers = json.loads(Path('answers.json').read_text())
assert len(queries) == len(answers)
assert len(engine.rows) == len(engine.matrix)
np.testing.assert_allclose(np.linalg.norm(engine.matrix, axis=1), 1, atol=1e-5)
for q, a in zip(queries, answers):
    assert a['id'] == q['id'] and a['status'] == 'FOUND'
    scores = engine.scores(q['text'])
    top = int(scores.argmax())
    assert engine.rows[top] == [a['video_id'], a['time_s']]
    assert abs(scores[top]-a['score']) < 1e-6
    print(q['id'], 'top 5:', [engine.rows[i] for i in scores.argsort()[-5:][::-1]])
raw_answers = json.loads(Path('baseline.json').read_text())
if [a['id'] for a in raw_answers] == [q['id'] for q in queries]:
    for q, a in zip(queries, raw_answers):
        scores = engine.scores(q['text'], raw=True)
        assert engine.rows[int(scores.argmax())] == [a['video_id'], a['time_s']]
        assert abs(scores.max()-a['score']) < 1e-6
engine.rows = [('renamed-'+v,t) for v,t in engine.rows]
result = engine.answer(dict(id='new',text='vehicles in an outdoor parking area'))
assert result['id']=='new' and result['video_id'].startswith('renamed-')
print('Checks passed', result)
