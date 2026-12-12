"""Download and verify the complete Kernel-RSI seed evaluation supplement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import stat
import tempfile
import zipfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract(source, output):
    manifest = json.loads((source / 'MANIFEST.json').read_text(encoding='utf-8'))
    if manifest['format'] != 'kernel-rsi-evaluation-v1':
        raise ValueError('Unsupported evaluation bundle')
    archive_name, root = manifest['archive'], manifest['archive_root']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+\.zip', archive_name) or not re.fullmatch(r'[A-Za-z0-9_-]+', root):
        raise ValueError('Unsafe archive name or root')
    archive = source / archive_name
    if archive.stat().st_size != manifest['archive_bytes'] or digest(archive) != manifest['archive_sha256']:
        raise ValueError('Evaluation archive checksum mismatch')
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to replace {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = root + '/'
    with tempfile.TemporaryDirectory(prefix='.kernel-rsi-evaluation-', dir=output.parent) as tmp, zipfile.ZipFile(archive) as z:
        stage = Path(tmp) / 'data'
        stage.mkdir()
        checks = json.loads(z.read(prefix + 'CHECKSUMS.json'))
        seen = set()
        members = []
        for member in z.infolist():
            name = member.filename
            if not name.startswith(prefix) or '\\' in name or ':' in name:
                raise ValueError('Unsafe archive path')
            relative = name[len(prefix):]
            if not relative or any(p in {'', '.', '..'} for p in relative.split('/')):
                raise ValueError('Unsafe archive path')
            if stat.S_ISLNK(member.external_attr >> 16) or member.is_dir() or relative in seen:
                raise ValueError('Unexpected link, directory or duplicate entry')
            seen.add(relative)
            members.append((member, relative))
        if seen != set(checks) | {'CHECKSUMS.json'} or len(seen) != manifest['files']:
            raise ValueError('Evaluation file set mismatch')
        def write_member(item):
            member, relative = item
            data = z.read(member)
            if relative != 'CHECKSUMS.json':
                expected = checks.get(relative)
                if expected is None or len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
                    raise ValueError('Evaluation file checksum mismatch: ' + relative)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(write_member, members):
                pass
        stage.rename(output)
    print(f'Verified evaluation supplement extracted to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='Multilingual-Multimodal-NLP/Kernel-RSI')
    parser.add_argument('--revision', default='main', help='Resolved to one immutable HF commit')
    parser.add_argument('--source', type=Path, help='Local directory containing evaluation MANIFEST.json and ZIP')
    parser.add_argument('--output', type=Path, default=Path('evaluation-data'))
    args = parser.parse_args()
    source = args.source
    if source is None:
        from huggingface_hub import HfApi, snapshot_download
        revision = HfApi().repo_info(args.repo, repo_type='dataset', revision=args.revision).sha
        print(f'Downloading evaluation supplement from {args.repo}@{revision}')
        snapshot = Path(snapshot_download(args.repo, repo_type='dataset', revision=revision,
            allow_patterns=['evaluation/MANIFEST.json', 'evaluation/kernel-rsi-evaluation-v1.zip']))
        source = snapshot / 'evaluation'
    extract(source, args.output)


if __name__ == '__main__':
    main()
