import os, json
from pathlib import Path

work_dir = Path('nayeem_kaggle_smoke_test_cpu')
work_dir.mkdir(exist_ok=True)

meta = {
    'id': 'nayeem898/flag-smoke-test-cpu-fast',
    'title': 'FLAG Smoke Test CPU Fast',
    'code_file': 'kaggle_smoke_test_cpu.ipynb',
    'language': 'python',
    'kernel_type': 'notebook',
    'is_private': 'true',
    'enable_gpu': 'false',
    'enable_internet': 'true',
    'dataset_sources': [
        'nayeem898/flag-face-raw-images',
        'nayeem898/flag-benchmark-features'
    ]
}

with open(work_dir / 'kernel-metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)

# Load existing notebook and adapt
with open('nayeem_kaggle_smoke_test/kaggle_smoke_test.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Update cell 2 to allow CPU
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        target_str = "assert torch.cuda.is_available(), 'CRITICAL ERROR: CUDA is not available on this Kaggle accelerator!'"
        if target_str in src:
            new_src = src.replace(target_str, "print('[+] Running on device:', device)")
            cell['source'] = [new_src]
            break

with open(work_dir / 'kaggle_smoke_test_cpu.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('[+] Created and saved nayeem_kaggle_smoke_test_cpu!')
