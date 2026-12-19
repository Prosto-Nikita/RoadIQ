"""Download selected country ZIPs from the official RDD2022 release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import shutil
import struct
import subprocess
from time import time_ns
import zlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
URL = "https://ndownloader.figshare.com/files/38030910"
ARCHIVE_SIZE = 13_264_172_619
COUNTRIES = ("Czech", "India", "Japan", "United_States")


def fetch_range(start, end, output=None):
    length = end - start + 1
    command = [
        "curl.exe", "--fail", "--location", "--silent", "--show-error",
        "--retry", "2", "--max-time", "600", "--max-filesize", str(length),
        "--range", f"{start}-{end}", "--write-out", "\n%{http_code} %header{content-range}",
    ]
    if output is not None:
        command.extend(["--output", str(output)])
    for _ in range(3):
        response_url = f"{URL}?download=1&request={time_ns()}"
        result = subprocess.run([*command, response_url], capture_output=True)
        if not result.returncode or b"403" not in result.stderr:
            break
    if result.returncode:
        raise OSError(result.stderr.decode(errors="replace").strip())
    data, _, status = result.stdout.rpartition(b"\n")
    if status != f"206 bytes {start}-{end}/{ARCHIVE_SIZE}".encode():
        raise OSError("Figshare не вернул запрошенный диапазон архива.")
    if (len(data) if output is None else output.stat().st_size) != length:
        raise OSError("Неполный ответ Figshare.")
    return data


class RemoteArchive:
    def __init__(self, base=0, size=ARCHIVE_SIZE):
        self.base = base
        self.size = size
        self.offset = 0
        self.tail = None

    def seek(self, offset, whence=0):
        self.offset = {0: 0, 1: self.offset, 2: self.size}[whence] + offset
        if self.offset < 0:
            raise OSError("Отрицательное смещение в архиве.")
        return self.offset

    def tell(self):
        return self.offset

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.offset + length, self.size)
        if end <= self.offset:
            return b""
        tail_start = max(0, self.size - 65536)
        if self.offset >= tail_start:
            if self.tail is None:
                self.tail = fetch_range(self.base + tail_start, self.base + self.size - 1)
            data = self.tail[self.offset - tail_start:end - tail_start]
        else:
            data = fetch_range(self.base + self.offset, self.base + end - 1)
        self.offset = end
        return data


def checksum(path):
    crc = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return crc


def download(remote, member, destination, workers=8):
    if destination.exists():
        if destination.stat().st_size != member.file_size or checksum(destination) != member.CRC:
            raise ValueError(f"{destination.name}: сохранённый ZIP не соответствует официальному архиву.")
        print(f"{destination.name}: CRC32 подтверждён", flush=True)
        return
    if member.compress_type != ZIP_STORED or member.flag_bits & 1:
        raise ValueError("Figshare изменил упаковку вложенного ZIP.")
    remote.seek(member.header_offset)
    header = remote.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Повреждён заголовок вложенного ZIP.")
    name_size, extra_size = struct.unpack_from("<HH", header, 26)
    start = member.header_offset + 30 + name_size + extra_size
    part = destination.with_suffix(".zip.part")
    fragments = destination.with_suffix(".fragments")
    fragments.mkdir(exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    block_size = 2 * 1024 * 1024

    def fetch(offset):
        end = min(offset + block_size, member.file_size)
        chunk = fragments / str(offset)
        if not chunk.exists():
            temporary = chunk.with_suffix(".tmp")
            fetch_range(start + offset, start + end - 1, temporary)
            temporary.replace(chunk)
        if chunk.stat().st_size != end - offset:
            raise OSError(f"{chunk.name}: неверный размер фрагмента")
        return chunk, end

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in range(have, member.file_size, workers * block_size):
            offsets = range(batch, min(batch + workers * block_size, member.file_size), block_size)
            for chunk, end in pool.map(fetch, offsets):
                with chunk.open("rb") as source, part.open("ab") as stream:
                    shutil.copyfileobj(source, stream, length=1024 * 1024)
                chunk.unlink()
                print(f"{destination.name}: {end / 1e6:.0f} из {member.file_size / 1e6:.0f} МБ", flush=True)
    if not part.exists() or part.stat().st_size != member.file_size or checksum(part) != member.CRC:
        raise ValueError(f"{part.name}: размер или CRC32 не совпадают.")
    part.rename(destination)
    if not any(fragments.iterdir()):
        fragments.rmdir()
    print(f"{destination.name}: загружен, CRC32 подтверждён", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("countries", choices=COUNTRIES, nargs="+")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    args = parser.parse_args()
    target = ROOT / "data" / "rdd2022" / "raw"
    target.mkdir(parents=True, exist_ok=True)
    remote = RemoteArchive()
    with ZipFile(remote) as archive:
        for country in args.countries:
            path = f"RDD2022/{country}.zip"
            download(remote, archive.getinfo(path), target / f"RDD2022_{country}.zip", args.workers)


if __name__ == "__main__":
    main()
