import io
import requests
import zipfile

class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        # Head request to get size
        resp = self.session.head(url, allow_redirects=True)
        self.size = int(resp.headers.get('Content-Length', 0))
        self.pos = 0

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size == -1 or self.pos + size > self.size:
            size = self.size - self.pos
        if size <= 0:
            return b''
        headers = {'Range': f'bytes={self.pos}-{self.pos + size - 1}'}
        resp = self.session.get(self.url, headers=headers)
        self.pos += len(resp.content)
        return resp.content

if __name__ == '__main__':
    url = 'https://huggingface.co/datasets/ProgramComputer/voxceleb/resolve/main/vox2/vox2_test_mp4.zip'
    print(f'Testing HTTPRangeFile on {url}...')
    rf = HTTPRangeFile(url)
    print(f'File size: {rf.size / 1e9:.2f} GB')
    zf = zipfile.ZipFile(rf)
    namelist = zf.namelist()
    print(f'Total files in remote zip: {len(namelist)}')
    print('Sample files:', namelist[:5])
