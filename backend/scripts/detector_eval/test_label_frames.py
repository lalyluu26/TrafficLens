import copy
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from label_frames import make_handler, validate


class LabelToolTest(unittest.TestCase):
    def setUp(self):
        self.reference = {'dataset_sha256': 'test-video', 'classes': ['car','bus','truck','motorcycle'],
                          'frames': [{'frame_id':1,'image':'images/frame_0001.png','width':848,'height':480,
                                      'reviewed':False,'objects':[{'class':'bus','bbox':[10,20,100,150]}],
                                      'ignored_regions':[]}]}

    def test_rejects_wrong_video_and_invalid_box(self):
        row = copy.deepcopy(self.reference)
        row['dataset_sha256'] = 'another-video'
        with self.assertRaises(ValueError): validate(row, self.reference)
        for box in ([0,0,900,20],[30,30,20,40],[0,0,float('nan'),20]):
            row = copy.deepcopy(self.reference)
            row['frames'][0]['objects'][0]['bbox'] = box
            with self.assertRaises(ValueError): validate(row, self.reference)

    def test_new_segment_uses_its_own_title_and_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp); ref=copy.deepcopy(self.reference)
            ref.update(review_title='01:20–01:40 <test>', preview_clip='dot3_0080_0100.mp4')
            (data/'annotations-assistant-draft.json').write_text(json.dumps(ref),encoding='utf-8')
            (data/'dot3_0080_0100.mp4').write_bytes(b'new-segment-clip')
            server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(data))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            url='http://127.0.0.1:'+str(server.server_port)
            try:
                with urllib.request.urlopen(url) as response:
                    page=response.read().decode('utf-8')
                    self.assertIn('01:20–01:40 &lt;test&gt;',page)
                    self.assertNotIn('<h2>Đợt 3 · 01:00–01:20',page)
                with urllib.request.urlopen(url+'/clip') as response:
                    self.assertEqual(response.read(),b'new-segment-clip')
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(url+'/api/export')
            finally:
                server.shutdown();server.server_close()

    def test_draft_cannot_export_then_review_persists_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            original = json.dumps(self.reference)
            (data/'annotations-assistant-draft.json').write_text(original)
            server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(data))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = 'http://127.0.0.1:'+str(server.server_port)
            try:
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(url+'/api/export')
                self.assertEqual(error.exception.code, 400)
                payload = copy.deepcopy(self.reference)
                payload['frames'][0]['reviewed'] = True
                request = urllib.request.Request(url+'/api/labels',data=json.dumps(payload).encode(),
                                                 headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(request) as response: self.assertEqual(response.status,200)
                with urllib.request.urlopen(url+'/api/export') as response:
                    self.assertEqual(json.load(response)['status'],'human_reviewed')
                self.assertTrue((data/'annotations-user.json').exists())
                self.assertEqual((data/'annotations-assistant-draft.json').read_text(),original)
            finally:
                server.shutdown()
                server.server_close()

    def test_tracking_id_is_preserved_and_required_before_review(self):
        ref=copy.deepcopy(self.reference); ref['annotation_mode']='tracking'
        payload=copy.deepcopy(ref)
        self.assertIsNone(validate(payload,ref)['frames'][0]['objects'][0]['track_id'])
        payload['frames'][0]['reviewed']=True
        with self.assertRaises(ValueError): validate(payload,ref)
        payload['frames'][0]['objects'][0]['track_id']='bus_001'
        self.assertEqual(validate(payload,ref)['frames'][0]['objects'][0]['track_id'],'bus_001')

    def test_tracking_rejects_duplicate_ids_and_cross_frame_class_changes(self):
        ref=copy.deepcopy(self.reference); ref['annotation_mode']='tracking'
        payload=copy.deepcopy(ref); obj=payload['frames'][0]['objects'][0]; obj['track_id']='v1'
        payload['frames'][0]['objects'].append(copy.deepcopy(obj))
        with self.assertRaises(ValueError): validate(payload,ref)
        ref['frames'].append(copy.deepcopy(ref['frames'][0])); ref['frames'][1]['frame_id']=2
        payload=copy.deepcopy(ref)
        for f in payload['frames']: f['objects'][0]['track_id']='v1'
        self.assertEqual(validate(payload,ref)['frames'][1]['objects'][0]['track_id'],'v1')
        payload['frames'][1]['objects'][0]['class']='truck'
        with self.assertRaises(ValueError): validate(payload,ref)

    def test_tracking_saves_to_separate_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp); ref=copy.deepcopy(self.reference); ref['annotation_mode']='tracking'
            (data/'tracking-assistant-draft.json').write_text(json.dumps(ref))
            server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(data,'tracking'))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            url='http://127.0.0.1:'+str(server.server_port)
            try:
                with self.assertRaises(urllib.error.HTTPError): urllib.request.urlopen(url+'/api/export')
                ref['frames'][0]['reviewed']=True
                ref['frames'][0]['objects'][0]['track_id']='bus_001'
                req=urllib.request.Request(url+'/api/labels',data=json.dumps(ref).encode(),headers={'Content-Type':'application/json'})
                urllib.request.urlopen(req).close()
                with urllib.request.urlopen(url+'/api/export') as response:
                    self.assertIn('final-tracking',response.headers['Content-Disposition'])
                self.assertTrue((data/'tracking-user.json').exists())
                self.assertFalse((data/'annotations-user.json').exists())
            finally:
                server.shutdown(); server.server_close()


if __name__=='__main__': unittest.main()
