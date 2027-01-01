import copy
import json
from pathlib import Path
import tempfile
import unittest

from evaluate_tracking_holdout import require_review


class HoldoutReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.data=Path(self.temp.name)
        self.ref=dict(dataset_sha256='holdout',annotation_mode='tracking',classes=['car'],
            frames=[dict(frame_id=i,image=f'images/frame_{i:04d}.png',width=848,height=480,
                         objects=[dict(id=f'f{i}_o1',**{'class':'car'},bbox=[10,20,80,90],track_id='car_001')],
                         ignored_regions=[],reviewed=False) for i in [1,2]])
        self.store('tracking-assistant-draft.json',self.ref)

    def tearDown(self): self.temp.cleanup()
    def store(self,name,data): (self.data/name).write_text(json.dumps(data),encoding='utf-8')

    def test_missing_user_review_cannot_be_scored(self):
        with self.assertRaises(ValueError): require_review(self.data)
        self.assertFalse((self.data/'final-tracking-annotations.json').exists())

    def test_partial_review_cannot_be_scored(self):
        doc=copy.deepcopy(self.ref);doc['frames'][0]['reviewed']=True
        self.store('tracking-user.json',doc)
        with self.assertRaises(ValueError): require_review(self.data)

    def test_complete_review_preserves_ids_and_does_not_change_source(self):
        doc=copy.deepcopy(self.ref)
        for f in doc['frames']: f['reviewed']=True
        self.store('tracking-user.json',doc)
        original=(self.data/'tracking-user.json').read_bytes()
        result=require_review(self.data)
        self.assertTrue(all(f['reviewed'] for f in result['frames']))
        self.assertEqual(result['frames'][1]['objects'][0]['track_id'],'car_001')
        self.assertEqual((self.data/'tracking-user.json').read_bytes(),original)
        self.assertFalse((self.data/'final-tracking-annotations.json').exists())


if __name__=='__main__': unittest.main()
