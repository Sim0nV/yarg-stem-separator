"""Read and write .sng song packages (the single-file song format YARG and Clone Hero play).

A .sng holds a song folder's files in one file:
  "SNGPKG", version (uint32), a 16-byte XOR mask
  metadata: byte length (uint64), count (uint64), then key / value pairs (int32 length + UTF-8);
            these are the song.ini [song] values, as a .sng has no song.ini of its own
  file index: byte length (uint64), count (uint64), then per file: name length (uint8), name,
            size (uint64), offset of its data from the start of the file (uint64)
  file data: byte length (uint64), then every file's bytes, each byte i XORed with
            mask[i % 16] ^ (i % 256)
All numbers are little-endian. The rest of the program works on a .sng by unpacking it into
a folder (with a song.ini made from its metadata) and packing that folder back up.

  python sngfile.py "path/to/song.sng" [out folder]
"""

import os
import secrets
import struct
import sys
from pathlib import Path

MAGIC = b"SNGPKG"
VERSION = 1


def looks_like_sng(path):
    try:
        with open(path, "rb") as f:
            return f.read(6) == MAGIC
    except OSError:
        return False


def _unmask(data, mask):
    """XOR every byte i of data with mask[i % 16] ^ (i % 256) (the same call masks and unmasks)."""
    import numpy as np
    key = np.array([mask[i % 16] ^ (i % 256) for i in range(256)], np.uint8)  # repeats every 256 bytes
    return (np.frombuffer(data, np.uint8) ^ np.resize(key, len(data))).tobytes()


def read_index(path):
    """(metadata {key: value}, [(file name, size, offset)], mask) without reading the file data."""
    with open(path, "rb") as f:
        head = f.read(26)
        if head[:6] != MAGIC:
            raise ValueError(f"{Path(path).name} isn't a .sng package")
        mask = head[10:26]
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta_raw = f.read(meta_len)
        (index_len,) = struct.unpack("<Q", f.read(8))
        index_raw = f.read(index_len)
    meta, o = {}, 8
    for _ in range(struct.unpack_from("<Q", meta_raw)[0]):
        (n,) = struct.unpack_from("<i", meta_raw, o)
        key = meta_raw[o + 4:o + 4 + n].decode("utf-8", "replace")
        o += 4 + n
        (n,) = struct.unpack_from("<i", meta_raw, o)
        meta[key] = meta_raw[o + 4:o + 4 + n].decode("utf-8", "replace")
        o += 4 + n
    files, o = [], 8
    for _ in range(struct.unpack_from("<Q", index_raw)[0]):
        n = index_raw[o]
        name = index_raw[o + 1:o + 1 + n].decode("utf-8", "replace")
        size, offset = struct.unpack_from("<QQ", index_raw, o + 1 + n)
        files.append((name, size, offset))
        o += 17 + n
    return meta, files, mask


def file_names(path):
    return [name for name, _, _ in read_index(path)[1]]


def extract(path, dest):
    """Unpack a .sng into the folder dest, writing a song.ini from its metadata. Returns the metadata."""
    meta, files, mask = read_index(path)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as f:
        for name, size, offset in files:
            if Path(name).name != name or name.lower() == "song.ini":
                continue  # only plain file names; song.ini comes from the metadata
            f.seek(offset)
            (dest / name).write_bytes(_unmask(f.read(size), mask))
    lines = ["[song]"] + [f"{k} = {v}" for k, v in meta.items() if "\n" not in k + v]
    (dest / "song.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


def write(path, meta, files):
    """Write a .sng: meta {key: value}, files [(name, folder path of its contents)]."""
    mask = secrets.token_bytes(16)
    enc = lambda s: s.encode("utf-8")  # noqa: E731
    meta_raw = struct.pack("<Q", len(meta)) + b"".join(
        struct.pack("<i", len(enc(k))) + enc(k) + struct.pack("<i", len(enc(v))) + enc(v) for k, v in meta.items())
    sizes = [Path(p).stat().st_size for _, p in files]
    index_len = 8 + sum(17 + len(enc(n)) for n, _ in files)
    offset = 26 + 8 + len(meta_raw) + 8 + index_len + 8
    index_raw = struct.pack("<Q", len(files))
    for (name, _), size in zip(files, sizes):
        if len(enc(name)) > 255:
            raise ValueError(f"file name too long for a .sng: {name}")
        index_raw += bytes([len(enc(name))]) + enc(name) + struct.pack("<QQ", size, offset)
        offset += size
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", VERSION) + mask)
        f.write(struct.pack("<Q", len(meta_raw)) + meta_raw)
        f.write(struct.pack("<Q", len(index_raw)) + index_raw)
        f.write(struct.pack("<Q", sum(sizes)))
        for _, p in files:
            f.write(_unmask(Path(p).read_bytes(), mask))


def pack(folder, path):
    """Pack a folder unpacked by extract() back into the .sng at path (replaced only once it's written).

    song.ini becomes the metadata; every other file goes in as it is."""
    import chartfile
    folder, path = Path(folder), Path(path)
    meta = chartfile.ini_values(folder / "song.ini")
    files = [(p.name, p) for p in sorted(folder.iterdir()) if p.is_file() and p.name.lower() != "song.ini"]
    tmp = path.with_name(path.name + ".stemsplit-tmp")
    try:
        write(tmp, meta, files)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    src = Path(sys.argv[1])
    meta, files, _ = read_index(src)
    for name, size, _ in files:
        print(f"{size:>12,}  {name}")
    if len(sys.argv) > 2:
        extract(src, sys.argv[2])
        print(f"unpacked into {sys.argv[2]}")


if __name__ == "__main__":
    main()
