import requests

def check_file(fid, name):
    url = f'https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t'
    resp = requests.get(url, stream=True, timeout=10)
    ctype = resp.headers.get('Content-Type', '')
    clen = resp.headers.get('Content-Length', 'unknown')
    if 'text/html' in ctype:
        # read first 1000 chars
        head = resp.raw.read(1000).decode('utf-8', errors='ignore')
        if 'Quota exceeded' in head:
            print(f'[-] {name} ({fid}): Google Drive Quota Exceeded')
        else:
            print(f'[*] {name} ({fid}): HTML response ({head[:100]}...)')
    else:
        print(f'[+] {name} ({fid}): READY! Content-Type={ctype}, Size={clen} bytes')

if __name__ == '__main__':
    for fid, name in [
        ('1TwjKmLp4zCYc0Cs_WmWBkOFuhlbVe8Iw', 'MAV-Celeb v1 Train'),
        ('1ZH3JVBEMtEmfKc24EZ7R1ZWXf4hZIkgq', 'MAV-Celeb v3 Train'),
        ('1vD0_1HyCoymxrMbJYz_y25GKAHNjVw9V', 'MAV-Celeb v3 Test'),
        ('1BrUmehrzY5Vl0p0tawc7TBZGIvTA3jdm', 'MAV-Celeb v1 Complete'),
        ('1J3O2RMETZB9hgSuFlJHWPS0Qc3uKHw3h', 'MAV-Celeb v1 Test'),
        ('1OY2x3G6JnA7g779CADhA3FCCrrrL0gSE', 'MAV-Celeb v2 Complete')
    ]:
        check_file(fid, name)
