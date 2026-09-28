import re
import requests

def get_drive_download_stream(file_id):
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    url = f'https://drive.google.com/uc?id={file_id}&export=download'
    resp = session.get(url, stream=True)
    if 'text/html' in resp.headers.get('Content-Type', ''):
        content = resp.text
        # parse form action and inputs
        form_match = re.search(r'<form.*?action=[\'"](.*?)[\'"].*?>(.*?)</form>', content, re.DOTALL)
        if form_match:
            action = form_match.group(1)
            inputs = dict(re.findall(r'name=[\'"](.*?)[\'"].*?value=[\'"](.*?)[\'"]', form_match.group(2)))
            print(f'Sending GET to {action} with {inputs}')
            resp = session.get(action, params=inputs, stream=True)
            return resp
    return resp

if __name__ == '__main__':
    r = get_drive_download_stream('1TwjKmLp4zCYc0Cs_WmWBkOFuhlbVe8Iw')
    print('Status:', r.status_code)
    print('Content-Type:', r.headers.get('Content-Type'))
