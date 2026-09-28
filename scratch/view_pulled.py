import json

with open('scratch/pulled_ext3/flag-ext3-mavceleb-v3-clean-extraction.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for idx, cell in enumerate(nb['cells']):
    print(f'=== CELL {idx} ({cell["cell_type"]}) ===')
    outputs = cell.get('outputs', [])
    for out in outputs:
        if 'text' in out:
            print('TEXT:', ''.join(out['text'])[:300])
        if 'traceback' in out:
            print('TRACEBACK:\n', '\n'.join(out['traceback']))
