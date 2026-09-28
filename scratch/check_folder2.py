import urllib.request
import re

url = 'https://drive.google.com/drive/folders/1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req).read().decode('utf-8', errors='ignore')
print('HTML Length:', len(html))

# search for filenames ending in .zip, .tar, .csv, .txt
names = set(re.findall(r'[\w\-\.]+\.(?:zip|tar|gz|csv|txt)', html))
print('Names:', names)

for m in re.finditer(r'\[\"([a-zA-Z0-9_-]{28,35})\",\[\"([^\"]+)\"', html):
    print(f'Match: {m.group(2)} -> {m.group(1)}')

# search around any .zip or .tar
for n in names:
    pos = html.find(n)
    if pos != -1:
        snippet = html[max(0, pos-150):min(len(html), pos+150)]
        ids = set(re.findall(r'[a-zA-Z0-9_-]{28,35}', snippet))
        print(f'{n}: {ids}')
