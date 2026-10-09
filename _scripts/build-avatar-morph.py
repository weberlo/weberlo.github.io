"""Pack the tuned DiffMorpher PNG sequence for reversible header playback.

Usage: python _scripts/build-avatar-morph.py /path/to/diffmorpher_timing_smooth_retimed
Requires Pillow. The source sequence runs human -> SpongeBob; the atlas reverses it.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
paths = sorted(args.source.glob('frame_[0-9][0-9][0-9].png'), reverse=True)
assert len(paths) == 193, 'Expected the tuned 193-frame sequence'
size, columns = 140, 14
rows = (len(paths) + columns - 1) // columns
atlas = Image.new('RGB', (columns * size, rows * size))
for index, path in enumerate(paths):
    with Image.open(path) as image:
        tile = image.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
        atlas.paste(tile, ((index % columns) * size, (index // columns) * size))
output = root/'images/avatar-morph.webp'
atlas.save(output, quality=95, method=6)
with Image.open(output) as image:
    image.load()
    assert image.size == atlas.size, 'Atlas geometry must match the player'
metadata = {
    'method': 'Dense DiffMorpher, curved alpha timing, visible-change retiming',
    'frames': len(paths), 'columns': columns, 'rows': rows, 'frame_size': size,
    'direction': 'SpongeBob to human', 'webp_quality': 95,
    'hover_delay_ms': 5000, 'morph_duration_ms': 8000,
    'asset_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
    'source_run': json.loads((args.source/'run.json').read_text()),
}
metadata['source_run'].pop('source', None)
(root/'_scripts/avatar-morph.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(f'{len(paths)} frames, {atlas.width}x{atlas.height}, {output.stat().st_size:,} bytes')
