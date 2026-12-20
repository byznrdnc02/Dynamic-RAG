from collections import Counter
from pathlib import Path
import hashlib
import json
import re

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def dataset_root(project, config):
    pin = config.get('dataset')
    if pin is None:
        return project
    version = pin['version']
    if not re.fullmatch(r'reference-v[1-9][0-9]*', version):
        raise ValueError('Invalid reference dataset version')
    release_root = project/'dataset_versions'/version
    if sha(release_root/'datasets/sha256.json') != pin['manifest_sha256']:
        raise ValueError(f'Dataset manifest checksum mismatch: {version}')
    return release_root

def validate(root):
    dataset = root / 'datasets'
    manifest = read(dataset/'sha256.json')
    for relative, expected in manifest.items():
        if sha(dataset/relative) != expected:
            raise ValueError(f'Dataset checksum mismatch: {relative}')
    papers = read(dataset/'papers.json')
    spec = read(dataset/'split.json')
    splits = spec['groups']
    if spec['seed'] != 20261120 or [len(splits[s]) for s in ('train','validation','test')] != [9,3,3]:
        raise ValueError('Unexpected split')
    groups = [paper for split in splits.values() for paper in split]
    if Counter(groups) != Counter(papers.keys()):
        raise ValueError('Paper assignment overlap or coverage error')
    if len({entry['sha256'] for entry in papers.values()}) != len(papers):
        raise ValueError('Duplicate PDFs')
    for entry in papers.values():
        if sha(dataset/entry['path']) != entry['sha256']:
            raise ValueError('PDF checksum mismatch')
    questions, ids = set(), set()
    for split, members in splits.items():
        rows = read(dataset/f'{split}.json')
        if Counter(row['paper'] for row in rows) != Counter({p:5 for p in members}):
            raise ValueError('Unexpected question counts')
        for row in rows:
            question = ' '.join(row['question'].casefold().split())
            identifier = row['question_id']
            if (not question or question in questions or identifier in ids
                or not row['reference_answer'].strip() or row['split'] != split
                or identifier not in {f"{row['paper']}::Q{i}" for i in range(1,6)}):
                raise ValueError(f'Invalid question: {identifier}')
            questions.add(question)
            ids.add(identifier)
    return {'papers':len(papers),'questions':len(questions),'groups':{k:len(v) for k,v in splits.items()}}
