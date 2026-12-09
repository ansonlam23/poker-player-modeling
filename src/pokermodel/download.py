"""Fetch the HandHQ hands from the PHH dataset on Zenodo.

The Zenodo record is a single 20 GB zip and almost all of it is ACPC bot logs.
A zip keeps its table of contents (the central directory) at the end, so we
read just that with HTTP range requests, then download only the byte ranges
that hold HandHQ files. Each site/stake folder lands on disk as one blob plus
a small json member table, and `iter_group_files` reads files out of the blob.
"""

import http.client
import io
import json
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZIP_URL = "https://zenodo.org/api/records/17136841/files/poker-hand-histories.zip/content"
HANDHQ_PREFIX = "data/handhq/"
RAW_DIR = Path("data/raw/handhq")
INDEX_PATH = Path("data/raw/handhq_index.json")
CHUNK = 16 * 1024 * 1024
USER_AGENT = "pokermodel-downloader"
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_HEADER_SIG = 0x04034B50


def http_range(url, start, end, retries=7):
    """Bytes [start, end) of url, retrying with backoff on network trouble."""
    headers = {"Range": f"bytes={start}-{end - 1}", "User-Agent": USER_AGENT}
    problem = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) == end - start:
                return data
            problem = f"short read, {len(data)} of {end - start} bytes"
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            problem = str(exc)
        wait = 2 ** attempt
        print(f"  bytes {start}-{end}: {problem}, retrying in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"giving up on bytes {start}-{end} of {url}: {problem}")


class RangeFile(io.RawIOBase):
    """Just enough of a seekable remote file for zipfile to read the central directory."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            self.size = int(resp.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size)
        data = http_range(self.url, self.pos, end)
        buf[: len(data)] = data
        self.pos = end
        return len(data)


def group_of(name):
    """'data/handhq/PS-2009-07-01_2009-07-23_25NLH_OBFU/3/x.phhs' -> 'PS-2009-07-01_2009-07-23_25NLH_OBFU'."""
    return name[len(HANDHQ_PREFIX):].split("/")[0]


def fetch_index(url=ZIP_URL):
    """Every HandHQ file in the remote zip, with where its bytes live."""
    reader = io.BufferedReader(RangeFile(url), buffer_size=8 * 1024 * 1024)
    with zipfile.ZipFile(reader) as zf:
        infos = sorted(zf.infolist(), key=lambda info: info.header_offset)
        directory_start = zf.start_dir

    files = []
    for i, info in enumerate(infos):
        if info.is_dir() or not info.filename.startswith(HANDHQ_PREFIX):
            continue
        # a file's bytes run until the next file's local header starts
        if i + 1 < len(infos):
            next_offset = infos[i + 1].header_offset
        else:
            next_offset = directory_start
        files.append(
            {
                "name": info.filename,
                "group": group_of(info.filename),
                "offset": info.header_offset,
                "next_offset": next_offset,
                "compressed_size": info.compress_size,
                "size": info.file_size,
                "crc": info.CRC,
                "method": info.compress_type,
            }
        )
    return files


def load_index(refresh=False):
    if INDEX_PATH.exists() and not refresh:
        return json.loads(INDEX_PATH.read_text())
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    files = fetch_index()
    INDEX_PATH.write_text(json.dumps(files))
    return files


def list_groups(files):
    """{group: (file count, compressed bytes, uncompressed bytes)}"""
    groups = {}
    for f in files:
        count, packed, unpacked = groups.get(f["group"], (0, 0, 0))
        groups[f["group"]] = (count + 1, packed + f["compressed_size"], unpacked + f["size"])
    return groups


def blob_paths(group, out_dir=RAW_DIR):
    return out_dir / f"{group}.bin", out_dir / f"{group}.json"


def download_group(files, group, out_dir=RAW_DIR, workers=8, url=ZIP_URL):
    """Download one site/stake folder as a single byte span of the remote zip."""
    blob, table = blob_paths(group, out_dir)
    if blob.exists() and table.exists():
        print(f"{group}: already downloaded")
        return blob

    members = sorted((f for f in files if f["group"] == group), key=lambda f: f["offset"])
    if not members:
        raise ValueError(f"no HandHQ files in group {group}")
    start = members[0]["offset"]
    end = max(f["next_offset"] for f in members)
    packed = sum(f["compressed_size"] for f in members)
    span = end - start
    if span > 1.5 * packed + 1_000_000:
        print(f"{group}: warning, files are not contiguous ({span / 1e6:.0f} MB span for {packed / 1e6:.0f} MB of files)")

    out_dir.mkdir(parents=True, exist_ok=True)
    partial = blob.with_suffix(".part")
    chunks = [(lo, min(lo + CHUNK, end)) for lo in range(start, end, CHUNK)]
    print(f"{group}: {len(members)} files, {span / 1e6:.1f} MB in {len(chunks)} chunks", flush=True)

    fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, span)
        done = 0
        began = time.time()

        def fetch(chunk):
            lo, hi = chunk
            os.pwrite(fd, http_range(url, lo, hi), lo - start)
            return hi - lo

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for got in pool.map(fetch, chunks):
                done += got
                rate = done / max(time.time() - began, 1e-6) / 1e6
                print(f"  {group}: {done / 1e6:.0f}/{span / 1e6:.0f} MB ({rate:.1f} MB/s)", flush=True)
    finally:
        os.close(fd)

    table_rows = []
    for f in members:
        row = dict(f)
        row["rel_offset"] = f["offset"] - start
        table_rows.append(row)
    table.write_text(json.dumps({"group": group, "span_start": start, "files": table_rows}))
    partial.rename(blob)
    return blob


def inflate(raw, method):
    if method == zipfile.ZIP_STORED:
        return raw
    if method == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported zip compression method {method}")


def group_members(group, out_dir=RAW_DIR):
    _, table = blob_paths(group, out_dir)
    return json.loads(table.read_text())["files"]


def read_member(fh, member):
    """Text of one file inside an open group blob, CRC checked."""
    fh.seek(member["rel_offset"])
    fields = LOCAL_HEADER.unpack(fh.read(LOCAL_HEADER.size))
    if fields[0] != LOCAL_HEADER_SIG:
        raise ValueError(f"bad local header for {member['name']}")
    name_len = fields[9]
    extra_len = fields[10]
    fh.seek(member["rel_offset"] + LOCAL_HEADER.size + name_len + extra_len)
    data = inflate(fh.read(member["compressed_size"]), member["method"])
    if zlib.crc32(data) != member["crc"]:
        raise ValueError(f"CRC mismatch in {member['name']}")
    return data.decode("utf-8")


def iter_group_files(group, out_dir=RAW_DIR):
    """Yield (name, text) for every file in a downloaded group."""
    blob, _ = blob_paths(group, out_dir)
    with open(blob, "rb") as fh:
        for member in group_members(group, out_dir):
            yield member["name"], read_member(fh, member)


def downloaded_groups(out_dir=RAW_DIR):
    return sorted(p.stem for p in out_dir.glob("*.bin"))
