import urllib.request
import re
import json

for fid, name in [('1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod', 'MAV-Celeb v1'), ('1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw', 'MAV-Celeb v3')]:
    url = f'https://drive.google.com/drive/folders/{fid}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    html = urllib.request.urlopen(req).read().decode('utf-8', errors='ignore')
    print(f'=== {name} ===')
    
    # Look for [\"FILE_ID\",\"FILENAME\"
    # or [\"FILENAME\",...\"FILE_ID\"]
    for m in re.finditer(r'\[\"([a-zA-Z0-9_-]{25,45})\",\[\"(mavceleb[^\"]+)\"', html):
        print(f'Match 1: {m.group(2)} -> {m.group(1)}')
    
    for m in re.finditer(r'\[\"(mavceleb[^\"]+)\",\"([a-zA-Z0-9_-]{25,45})\"', html):
        print(f'Match 2: {m.group(1)} -> {m.group(2)}')

    # Search for occurrences of mavceleb
    for m in re.finditer(r'(mavceleb[a-zA-Z0-9_\.]*)', html):
        snippet = html[max(0, m.start()-100):min(len(html), m.end()+150)]
        # find 33-char drive IDs in snippet
        fids = re.findall(r'[a-zA-Z0-9_-]{28,35}', snippet)
        print(f"Snippet near {m.group(1)}: IDs={set(fids)}")
