"""Render only the selected frames, separately from retrieval."""
import argparse
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont, ImageOps

def extract(path, t):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        target = origin + round(t / stream.time_base)
        container.seek(target, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is not None and frame.pts >= target:
                if frame.pts != target:
                    raise ValueError(f'No exact frame at {t} in {path}')
                return frame.to_image()
    raise ValueError(f'Missing frame in {path}')



INK = '#102337'
GREEN = '#8BF2C9'
MUTED = '#B6CDE2'
WHITE = '#FFFFFF'


def label(draw, x, y, string, size=17, color=WHITE):
    draw.text((x, y), string, fill=color, font=ImageFont.load_default(size=size))


def render(folder, queries, before, after, output):
    paths = {p.stem: p for p in folder.iterdir() if p.suffix.lower() == '.mp4'}
    sheet = Image.new('RGB', (1280, 152 + 440 * len(queries)), INK)
    draw = ImageDraw.Draw(sheet)
    label(draw, 24, 16, '04    /    Event order and repeated search', 32)
    label(draw, 24, 65, 'FROZEN   /   Checkpoint 3', 19, MUTED)
    label(draw, 648, 65, 'UPDATED   /   Checkpoint 4', 19, GREEN)
    for i, (q, old, new) in enumerate(zip(queries, before, after, strict=True)):
        if not q['id'] == old['id'] == new['id']:
            raise ValueError('Query order differs between runs')
        y = 104 + i*440
        draw.line((24, y, 1256, y), fill='#3B536C')
        label(draw, 24, y+12, str(q['id']), 20, GREEN)
        label(draw, 97, y+12, q['text'], 16 if len(q['text']) > 110 else 19)
        for x, a, color in [(24, old, MUTED), (648, new, GREEN)]:
            if a['status'] == 'NOT_FOUND':
                draw.rectangle((x, y+48, x+607, y+389), fill='#1C344B')
                label(draw, x+28, y+177, 'NOT_FOUND', 26, GREEN)
                label(draw, x+28, y+225, 'See reports/comparison.csv for the evidence check.', 17)
                continue
            frame = extract(paths[a['video_id']], a['time_s'])
            fitted = ImageOps.pad(frame, (608,342), color='black')
            sheet.paste(fitted, (x, y+48))
            text = f"Rank 1     {a['video_id']}    /    {a['time_s']:.3f} s      Score   {a['score']:.4f}"
            label(draw, x, y+399, text, 18, color)
    label(draw, 24, sheet.height-40,
          'MEVA  /  Kitware and IARPA  /  CC BY 4.0   ·   AI2SEE excerpts, resized and labelled. See CREDIT.txt.', 15, MUTED)
    sheet.save(output, quality=93)
    if len(queries) >= 4:
        start = 104 + 440*(len(queries)-4)
        excerpt = Image.new('RGB',(sheet.width,104+sheet.height-start),INK)
        excerpt.paste(sheet.crop((0,0,sheet.width,104)))
        excerpt.paste(sheet.crop((0,start,sheet.width,sheet.height)),(0,104))
        excerpt.save(output.with_name('last_four.jpg'),quality=94)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--queries', type=Path, default=Path('queries.json'))
    parser.add_argument('--baseline', type=Path, default=Path('baseline.json'))
    parser.add_argument('--answers', type=Path, default=Path('answers.json'))
    parser.add_argument('--out', type=Path, default=Path('contact.jpg'))
    args = parser.parse_args()
    render(args.videos, *(json.loads(p.read_text(encoding='utf8'))
                         for p in (args.queries, args.baseline, args.answers)), args.out)
