from test_drive_dl import get_drive_download_stream

for fid, name in [
    ('1ZH3JVBEMtEmfKc24EZ7R1ZWXf4hZIkgq', 'v3_tran'),
    ('1vD0_1HyCoymxrMbJYz_y25GKAHNjVw9V', 'v3_test'),
    ('1BrUmehrzY5Vl0p0tawc7TBZGIvTA3jdm', 'v1_complete'),
    ('1J3O2RMETZB9hgSuFlJHWPS0Qc3uKHw3h', 'v1_test'),
    ('1OY2x3G6JnA7g779CADhA3FCCrrrL0gSE', 'v2_complete')
]:
    r = get_drive_download_stream(fid)
    if 'Quota exceeded' in r.text:
        print(f'{name} ({fid}): Quota exceeded')
    else:
        ctype = r.headers.get('Content-Type')
        clen = r.headers.get('Content-Length')
        print(f'{name} ({fid}): Available! Status={r.status_code}, Length={clen}, Content-Type={ctype}')
