"""Versioned, read-only frame catalog. Timestamps require explicit verified provenance."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

VIDEO = re.compile(r'[A-Za-z0-9_-]{1,100}', re.ASCII)
KINDS = {'objects', 'ocr', 'asr'}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_record(record):
    if not isinstance(record, dict) or not VIDEO.fullmatch(record.get('video_id', '')):
        raise ValueError('Invalid video_id')
    if type(record.get('frame_id')) is not int or record['frame_id'] < 0:
        raise ValueError('Invalid frame_id')
    timestamp = record.get('timestamp')
    if timestamp is not None:
        source = record.get('time_source', {})
        if not finite(timestamp) or timestamp < 0 or not isinstance(source, dict) or source.get('verified') is not True or not source.get('source'):
            raise ValueError('Timestamp needs finite seconds and verified time_source.source')
        if source.get('kind') not in ('pts', 'verified_map'):
            raise ValueError('Only decoded PTS or a verified map may supply timestamps')
    provenance = record.get('provenance')
    if not isinstance(provenance, dict) or not provenance.get('source'):
        raise ValueError('Record needs provenance.source')
    coverage = record.get('processed', [])
    if not isinstance(coverage, list) or not set(coverage) <= KINDS:
        raise ValueError('Unknown metadata coverage')
    objects = record.get('objects', {})
    if not isinstance(objects, dict) or any(not isinstance(k, str) or not k or type(v) is not int or v < 0 for k,v in objects.items()):
        raise ValueError('Objects must map label to nonnegative integer count')
    if objects and 'objects' not in coverage:
        raise ValueError('Objects require processed coverage')
    for kind in ('ocr', 'asr'):
        value = record.get(kind, '')
        if not isinstance(value, str) or len(value) > 100000:
            raise ValueError('Text metadata must be a bounded string')
        if value and kind not in coverage:
            raise ValueError('Text requires processed coverage')
    if record.get('video_path') and (not isinstance(record['video_path'],str) or not Path(record['video_path']).is_absolute()):
        raise ValueError('video_path must be an absolute operator-approved asset path')
    if record.get('video_path') and (record.get('video_alignment_verified') is not True or not record.get('video_source')):
        raise ValueError('Video playback requires verified alignment and source provenance')
    if record.get('image_url') is not None and not isinstance(record['image_url'], str):
        raise ValueError('Invalid image URL')
    return record


def build_catalog(records, output):
    """Build beside the target, publish atomically. Never update an active catalog."""
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new versioned catalog path; no in-place overwrite')
    output.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, name = tempfile.mkstemp(prefix=output.name, suffix='.tmp', dir=output.parent)
    import os
    os.close(fd)
    temporary = Path(name)
    database = sqlite3.connect(temporary)
    digest = hashlib.sha256()
    count = 0
    try:
        database.executescript('''
            CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE frames (video_id TEXT,frame_id INTEGER,time REAL,time_source TEXT,image_url TEXT,video_path TEXT,provenance TEXT,PRIMARY KEY(video_id,frame_id));
            CREATE INDEX frames_by_time ON frames(video_id,time);
            CREATE TABLE coverage (video_id TEXT,frame_id INTEGER,kind TEXT,PRIMARY KEY(video_id,frame_id,kind));
            CREATE TABLE objects (video_id TEXT,frame_id INTEGER,label TEXT,count INTEGER,PRIMARY KEY(video_id,frame_id,label));
            CREATE INDEX object_labels ON objects(label,count);
            CREATE TABLE ocr (video_id TEXT,frame_id INTEGER,text TEXT,PRIMARY KEY(video_id,frame_id));
            CREATE TABLE asr (video_id TEXT,frame_id INTEGER,text TEXT,PRIMARY KEY(video_id,frame_id));
        ''')
        for record in records:
            r = validate_record(record)
            key = (r['video_id'], r['frame_id'])
            digest.update(json.dumps(r, sort_keys=True, allow_nan=False).encode())
            database.execute('INSERT INTO frames VALUES (?,?,?,?,?,?,?)', (*key, r.get('timestamp'), json.dumps(r.get('time_source')), r.get('image_url'), r.get('video_path'), json.dumps(r['provenance'])))
            for kind in r.get('processed', []):
                database.execute('INSERT INTO coverage VALUES (?,?,?)', (*key, kind))
                if kind == 'objects':
                    database.executemany('INSERT INTO objects VALUES (?,?,?,?)', ((*key,label,number) for label,number in r.get('objects', {}).items()))
                else:
                    database.execute(f'INSERT INTO {kind} VALUES (?,?,?)', (*key, r.get(kind, '')))
            count += 1
        if count == 0:
            raise ValueError('Empty catalogs cannot activate features')
        database.executemany('INSERT INTO meta VALUES (?,?)', [('schema_version','1'),('source_sha256',digest.hexdigest()),('frame_count',str(count))])
        database.commit()
        database.close()
        # Link is atomic and fails if another process published the same target.
        os.link(temporary, output)
    except Exception:
        database.close()
        raise
    finally:
        temporary.unlink(missing_ok=True)
    return {'frames':count, 'source_sha256':digest.hexdigest()}


