"""Local detection-label reviewer. Stores human edits separately from assistant drafts."""
import argparse
import copy
import html
import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def validate(payload, reference):
    tracking = reference.get('annotation_mode') == 'tracking'
    identity_classes = {}
    if payload.get('dataset_sha256') != reference['dataset_sha256']:
        raise ValueError('Sai video/dataset')
    rows = payload.get('frames', [])
    if len(rows) != len(reference['frames']):
        raise ValueError('Sai số frame')
    clean = copy.deepcopy(reference)
    for row, base, target in zip(rows, reference['frames'], clean['frames']):
        frame_ids = set()
        if row.get('frame_id') != base['frame_id'] or type(row.get('reviewed')) is not bool:
            raise ValueError('Sai frame hoặc trạng thái duyệt')
        target['objects'], target['ignored_regions'] = [], []
        for key in ('objects', 'ignored_regions'):
            items = row.get(key, [])
            if not isinstance(items, list) or len(items) > 1000:
                raise ValueError('Danh sách box không hợp lệ')
            for index, obj in enumerate(items):
                box = obj.get('bbox', [])
                if len(box) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in box):
                    raise ValueError('Tọa độ box không hợp lệ')
                x, y, a, b = box
                if not (0 <= x < a <= base['width'] and 0 <= y < b <= base['height']):
                    raise ValueError('Box vượt kích thước ảnh hoặc diện tích rỗng')
                if key == 'objects':
                    if obj.get('class') not in reference['classes']:
                        raise ValueError('Sai loại xe')
                    entry = {'id': f"f{base['frame_id']}_o{index+1}", 'class': obj['class'], 'bbox': box,
                             'source': 'human_reviewed' if row['reviewed'] else 'draft_pending_review'}
                    if tracking:
                        tid = obj.get('track_id')
                        if tid == '': tid = None
                        if tid is not None:
                            if not isinstance(tid, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', tid):
                                raise ValueError('ID chỉ dùng chữ/số/gạch dưới/gạch ngang, tối đa 64 ký tự')
                            if tid in frame_ids:
                                raise ValueError(f"Ảnh {base['frame_id']}: ID {tid} bị dùng cho hai box")
                            if tid in identity_classes and identity_classes[tid] != obj['class']:
                                raise ValueError(f'ID {tid} đang có hai loại xe khác nhau')
                            frame_ids.add(tid)
                            identity_classes[tid] = obj['class']
                        if row['reviewed'] and tid is None:
                            raise ValueError(f"Ảnh {base['frame_id']}: chưa gán ID cho tất cả xe")
                        entry['track_id'] = tid
                else:
                    entry = {'bbox': box, 'reason': str(obj.get('reason', 'needs review'))[:500]}
                target[key].append(entry)
        target['reviewed'] = row['reviewed']
        target['review_notes'] = str(row.get('review_notes', ''))[:2000]
    clean['status'] = 'human_reviewed' if all(f['reviewed'] for f in clean['frames']) else 'human_review_in_progress'
    return clean


def make_handler(data, mode='detection'):
    tracking = mode == 'tracking'
    initial = data / ('tracking-assistant-draft.json' if tracking else 'annotations-assistant-draft.json')
    reference = json.loads(initial.read_text(encoding='utf-8'))
    saved = data / ('tracking-user.json' if tracking else 'annotations-user.json')
    html_path = Path(__file__).with_name('label_frames.html')

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, mime='application/json; charset=utf-8', download=False):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if download:
                filename = 'final-tracking-annotations.json' if tracking else 'final-annotations.json'
                self.send_header('Content-Disposition', 'attachment; filename="'+filename+'"')
            self.end_headers()
            self.wfile.write(body)

        def current(self):
            return validate(json.loads(saved.read_text(encoding='utf-8')), reference) if saved.exists() else reference

        def do_GET(self):
            try:
                if self.path == '/':
                    page = html_path.read_text(encoding='utf-8')
                    if reference.get('review_title'):
                        page = page.replace('<h2>Đợt 3 · 01:00–01:20 · 20 ảnh</h2>',
                                            '<h2>'+html.escape(reference['review_title'])+'</h2>')
                    self.send(200, page.encode('utf-8'), 'text/html; charset=utf-8')
                elif self.path == '/api/labels':
                    self.send(200, json.dumps(self.current(), ensure_ascii=False).encode())
                elif self.path == '/api/export':
                    document = self.current()
                    if not all(f['reviewed'] for f in document['frames']):
                        raise ValueError('Cần duyệt đủ 20 ảnh trước khi xuất nhãn cuối')
                    self.send(200, json.dumps(document, ensure_ascii=False, indent=2).encode(), download=True)
                elif self.path == '/clip':
                    clip = reference.get('preview_clip', 'dot3_0060_0080.mp4')
                    if Path(clip).name != clip:
                        raise ValueError('Tên clip không hợp lệ')
                    self.send(200, (data/clip).read_bytes(), 'video/mp4')
                elif re.fullmatch(r'/images/frame_\d{4}\.png', self.path):
                    path = data / self.path.lstrip('/')
                    self.send(200, path.read_bytes(), 'image/png')
                else:
                    self.send(404, b'{}')
            except (ValueError, OSError) as exc:
                self.send(400, json.dumps({'error': str(exc)}, ensure_ascii=False).encode())

        def do_POST(self):
            try:
                if self.path != '/api/labels':
                    self.send(404, b'{}')
                    return
                if self.headers.get('Origin') not in (None, f'http://{self.headers.get("Host")}'):
                    raise ValueError('Origin không hợp lệ')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 5_000_000:
                    raise ValueError('Payload quá lớn/rỗng')
                doc = validate(json.loads(self.rfile.read(length)), reference)
                temp = saved.with_suffix('.tmp')
                temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
                temp.replace(saved)
                self.send(200, json.dumps({'reviewed': sum(f['reviewed'] for f in doc['frames'])}).encode())
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self.send(400, json.dumps({'error': str(exc)}, ensure_ascii=False).encode())

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('backend/data/detection-labeling/dot3-0060-0080'))
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--mode', choices=['detection','tracking'], default='detection')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.data.resolve(), args.mode))
    print(f'Gán nhãn: http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()
