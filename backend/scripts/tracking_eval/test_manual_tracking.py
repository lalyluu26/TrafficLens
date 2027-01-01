"""Diagnostic matching regressions: identity 0, gaps and crowded crossings."""
import unittest

from audit_manual_tracking import audit


def gt(tid, box):
    return dict(track_id=tid, bbox=box, **{'class': 'car'})


def pred(tid, box, byte=0):
    return dict(track_id=tid, byte_id=byte, box=box, **{'class': 'car'})


class AuditTests(unittest.TestCase):
    def test_guard_can_switch_public_id_while_byte_id_stays(self):
        box = [0, 0, 10, 10]
        result = audit([dict(frame=1, gt=[gt('a', box)], predictions=[pred(0, box)]),
                        dict(frame=2, gt=[gt('a', box)], predictions=[pred(4, box)])])
        self.assertEqual(result['counts'], dict(TP=2, FN=0, FP=0, IDSW=1))
        self.assertEqual(result['identities'][0]['byte_ids'], [0])
        self.assertEqual(result['switches'][0]['from_id'], 0)

    def test_continuity_prevents_spurious_switch_at_crowded_crossing(self):
        a, b = [0, 0, 10, 10], [1, 0, 11, 10]
        targets = [gt('a', a), gt('b', b)]
        result = audit([dict(frame=1, gt=targets, predictions=[pred(0, a), pred(1, b)]),
                        dict(frame=2, gt=targets, predictions=[pred(0, b), pred(1, a)])])
        self.assertEqual(result['counts'], dict(TP=4, FN=0, FP=0, IDSW=0))

    def test_switch_is_counted_across_missed_frame(self):
        box = [0, 0, 10, 10]
        result = audit([dict(frame=1, gt=[gt('a', box)], predictions=[pred(0, box)]),
                        dict(frame=2, gt=[gt('a', box)], predictions=[]),
                        dict(frame=3, gt=[gt('a', box)], predictions=[pred(7, box)])])
        self.assertEqual(result['counts'], dict(TP=2, FN=1, FP=0, IDSW=1))

    def test_low_overlap_is_not_an_identity_match(self):
        result = audit([dict(frame=1, gt=[gt('a', [0, 0, 10, 10])],
                             predictions=[pred(0, [20, 20, 30, 30])])])
        self.assertEqual(result['counts'], dict(TP=0, FN=1, FP=1, IDSW=0))
        self.assertIsNone(result['observations'][0]['predicted_id'])


if __name__ == '__main__':
    unittest.main()
