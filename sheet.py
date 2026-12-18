"""Render only the selected frames, separately from retrieval."""
import argparse
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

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


def render(folder, answers, output):
    paths = {p.stem:p for p in folder.iterdir() if p.suffix.lower()=='.mp4'}
    sheet = Image.new('RGB', (970, 74+320*len(answers)), '#102338')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=17)
    draw.text((20, 10), '01   /   VIDEO SEARCH                                        TOP FRAME PER QUERY', font=title)
    for i, result in enumerate(answers):
        y = 50+i*320
        image = extract(paths[result['video_id']], result['time_s'])
        image.thumbnail((544,306))
        sheet.paste(image, (14,y))
        draw.text((586,y+60), str(result['id']), fill='#72e2cd', font=title)
        draw.text((586,y+110), f"{result['video_id']}    /    {result['time_s']:.3f} s", font=title)
        draw.text((586,y+158), f"Cosine similarity    {result['score']:.4f}", font=small)
    draw.text((15,sheet.height-24), 'MEVA  /  Kitware & IARPA   CC BY 4.0   |   AI2SEE excerpts   |   See CREDIT.txt', font=ImageFont.load_default(size=12))
    sheet.save(output, quality=94)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', type=Path, required=True)
    parser.add_argument('--answers', type=Path, default=Path('answers.json'))
    parser.add_argument('--out', type=Path, default=Path('contact.jpg'))
    args = parser.parse_args()
    render(args.videos, json.loads(args.answers.read_text()), args.out)
