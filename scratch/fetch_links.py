import urllib.request
import re

url = 'https://mavceleb.github.io/dataset/mavceleb-2024/competition.html'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req).read().decode('utf-8', errors='ignore')
print('HTML Length:', len(html))
links = re.findall(r'href=[\'"](.*?)[\'"]', html)
for l in links:
    if any(k in l.lower() for k in ['drive', 'github', 'download', 'codabench', 'zip', 'mav', 'vox']):
        print('LINK:', l)
