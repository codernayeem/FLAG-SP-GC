import urllib.request
import re

for fid, name in [('1TwjKmLp4zCYc0Cs_WmWBkOFuhlbVe8Iw', 'mavceleb_v1_train.zip'), ('1ZH3JVBEMtEmfKc24EZ7R1ZWXf4hZIkgq', 'mavceleb_v3_tran.zip')]:
    url = f'https://drive.google.com/uc?id={fid}&export=download'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        resp = urllib.request.urlopen(req)
        ctype = resp.headers.get('Content-Type')
        print(f'{name} ({fid}): Status {resp.status}, Content-Type: {ctype}')
        content = resp.read(4096).decode('utf-8', errors='ignore')
        print("HTML snippet:\n", content[:500])
        # Look for download form or action
        forms = re.findall(r'<form.*?action=[\'"](.*?)[\'"].*?>(.*?)</form>', content, re.DOTALL)
        for action, form_body in forms:
            print("Form action:", action)
            inputs = re.findall(r'name=[\'"](.*?)[\'"].*?value=[\'"](.*?)[\'"]', form_body)
            print("Form inputs:", inputs)
    except Exception as e:
        print(f'{name} error: {e}')
