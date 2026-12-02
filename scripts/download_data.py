"""Download the official archive with resume, retaining only 100 Hz data.

The archive trades extra bandwidth (500 Hz files are not extracted) for avoiding
43,598 individual waveform HTTP requests. All retained files are SHA256 checked.
"""
import argparse
import csv
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = 'https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip'
KEEP = {'ptbxl_database.csv', 'scp_statements.csv', 'SHA256SUMS.txt', 'LICENSE.txt',
        'ptbxl_v102_changelog.txt', 'ptbxl_v103_changelog.txt'}


def download(url, destination, retries=5):
    destination = Path(destination)
    partial = destination.with_suffix(destination.suffix + '.part')
    if destination.exists():
        return
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(request, timeout=120) as response:
                if offset and response.status != 206:
                    offset = 0  # Server does not support resume; restart safely.
                total = int(response.headers.get('Content-Length', 0)) + offset
                received, last = offset, time.monotonic()
                with partial.open('ab' if offset else 'wb') as stream:
                    while chunk := response.read(4 * 1024 * 1024):
                        stream.write(chunk)
                        received += len(chunk)
                        if time.monotonic() - last > 10:
                            print(f'Download {received / 1e6:.0f}/{total / 1e6:.0f} MB', flush=True)
                            last = time.monotonic()
                if total and received != total:
                    raise IOError(f'Incomplete download: {received}/{total}')
            partial.replace(destination)
            return
        except (OSError, ValueError) as error:
            print(f'Attempt {attempt + 1}/{retries}: {error}', flush=True)
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 16))


def verify(root):
    checksums = {}
    for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.lstrip('*').removeprefix('./')] = digest
    with (root / 'ptbxl_database.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    required = {f'{r["filename_lr"]}.{ext}' for r in rows for ext in ('hea', 'dat')}
    required.update({'ptbxl_database.csv', 'scp_statements.csv', 'LICENSE.txt'})
    for name in sorted(required):
        path = root / name
        if not path.is_file() or name not in checksums:
            raise ValueError(f'Missing file or checksum: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[name]:
            raise ValueError(f'SHA256 mismatch: {name}')
    result = {'version': '1.0.3', 'metadata_records': len(rows), 'verified_files': len(required),
              'waveform_files': len(rows) * 2, 'source': URL, 'integrity': 'SHA256 passed'}
    (root / 'download_manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/ptb-xl')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        archive = root.parent / 'ptb-xl-1.0.3.zip'
        download(URL, archive)
        with zipfile.ZipFile(archive) as source:
            count = 0
            for member in source.infolist():
                parts = PurePosixPath(member.filename).parts
                relative = PurePosixPath(*parts[1:])
                if '..' in relative.parts or relative.is_absolute():
                    raise ValueError('Unsafe archive path')
                if member.is_dir() or not (relative.name in KEEP or 'records100' in relative.parts):
                    continue
                target = root.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Re-extraction verifies ZIP CRC even for previously existing files.
                target.write_bytes(source.read(member))
                count += 1
                if count % 5000 == 0:
                    print(f'Extracted {count} selected files', flush=True)
    verify(root)


if __name__ == '__main__':
    main()
