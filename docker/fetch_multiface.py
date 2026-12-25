"""Fetch chosen frames of one Multiface expression (CC BY-NC 4.0) without the whole 6 GB archive.

usage: python3 fetch_multiface.py <data> [frame ...]

The archive is a plain tar on a server with range requests: its headers are walked once
(about 5 minutes, kept in <data>/index.csv), then only the wanted images are read. Resumable.
Result: <data>/images/<camera>/<frame>.png and <data>/KRT.
"""
import csv
import http.client
import io
import sys
import tarfile
import time
from pathlib import Path

HOST = "fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com"
ROOT = "/MugsyDataRelease/v0.0/identities/6795937/"
ARCHIVE = ROOT + "images--E057_Cheeks_Puffed.tar"
FRAMES = ["021897", "021918", "021939", "021960", "021981", "022002", "022023", "022044"]


class Remote:
    def __init__(self):
        self.conn = None

    def get(self, path, start=None, size=None, tries=20):
        headers = {} if start is None else {"Range": "bytes=%d-%d" % (start, start + size - 1)}
        for attempt in range(tries):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(HOST, timeout=60)
                self.conn.request("GET", path, headers=headers)
                reply = self.conn.getresponse()
                data = reply.read()
                if reply.status == (200 if start is None else 206) and size in (None, len(data)):
                    return data
                raise OSError("status %d" % reply.status)
            except (OSError, http.client.HTTPException):
                self.conn = None
                time.sleep(min(attempt + 1, 10))
        raise SystemExit("download failed: " + path)


def build_index(remote, index):
    rows, offset = [], 0
    while True:
        block = remote.get(ARCHIVE, offset, 512)
        if not block.strip(b"\0"):
            break
        info = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
        if info.isfile():
            rows.append((info.name, offset + 512, info.size))
        offset += 512 + (info.size + 511) // 512 * 512
    with open(index, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def main():
    data = Path(sys.argv[1])
    frames = set(sys.argv[2:] or FRAMES)
    data.mkdir(parents=True, exist_ok=True)
    remote = Remote()
    if not (data / "KRT").is_file():
        with tarfile.open(fileobj=io.BytesIO(remote.get(ROOT + "metadata.tar"))) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("/KRT"))
            (data / "KRT").write_bytes(tar.extractfile(member).read())
    index = data / "index.csv"
    if not index.is_file():
        build_index(remote, index)
    count = 0
    with open(index, newline="") as f:
        for name, offset, size in csv.reader(f):
            source = Path(name)
            if source.stem not in frames:
                continue
            target = data / "images" / source.parent.name / source.name
            if not (target.is_file() and target.stat().st_size == int(size)):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(remote.get(ARCHIVE, int(offset), int(size)))
            count += 1
    print("%d images in %s" % (count, data / "images"))


if __name__ == "__main__":
    main()
