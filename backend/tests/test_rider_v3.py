from types import SimpleNamespace

import numpy as np

from trafficlens.ai.riders import (collect, count_evidence, PALETTE, PROMPTS,
                                   RegionSample, RiderEncoder)
from trafficlens.pipeline.riders import summarize


def person(x=.5):
    return dict(x=x, y=.1, height=1., association=.9, sourceBox=[10,10,40,90],
                regionEvidence={'head':{},'shirt':{}})


def view(people, state='usable', reason=None):
    return dict(people=people, ambiguous=False, countEvidence=dict(state=state, reason=reason))


def test_missing_frames_are_not_votes_for_zero_or_against_observed_count():
    history = [(0,view([person()])),(333,view([person()]))]
    history += [(t,view([],'missing')) for t in range(666,3997,333)]
    result = summarize('motorcycle', {'motorcycle':history}, 'ltr', 'moving')
    assert result['count'] == 1
    assert result['countEvidence']['usableFrames'] == 2
    assert result['countEvidence']['agreeingFrames'] == 2
    assert result['countEvidence']['coverage'] < .2


def test_one_glimpse_disconnected_glimpses_and_weak_views_do_not_establish_count():
    for history in [[(0,view([person()]))],
                    [(0,view([person()])),(3000,view([person()]))],
                    [(0,view([person()],'partial')),(333,view([person()],'partial'))]]:
        assert summarize('motorcycle',{'motorcycle':history},'ltr','moving')['status'] == 'unknown'


def test_competing_counts_and_larger_partial_observation_remain_unknown():
    history = [(t,view([person()])) for t in (0,333,666)]
    history.append((999,view([person(.25),person(.75)],'partial')))
    result = summarize('motorcycle',{'motorcycle':history},'ltr','moving')
    assert result['status'] == 'unknown'
    assert result['countReason'] == 'count_support_below_60pct_or_larger_count_seen'


def test_count_evidence_distinguishes_missing_weak_and_clipped_people():
    assert count_evidence(view([]),[],(200,200,3)) == dict(state='missing',reason='no_person_detection')
    p = person();p['association'] = .2
    assert count_evidence(view([p]),[],(200,200,3))['reason'] == 'weak_person_association'
    p = person();p['sourceBox'][0] = 0
    assert count_evidence(view([p]),[],(200,200,3))['reason'] == 'person_cut_at_frame_boundary'


def test_rejected_nearby_rider_cannot_certify_smaller_count():
    image = np.zeros((240,400,3),np.uint8)
    raw = [('motorcycle',.94,(20,100,160,200)),('person',.92,(64,32,104,156)),
           ('person',.2,(29,32,59,156))]
    det = [dict(cls='motorcycle',bbox=raw[0][2],trackNo=1)]
    collect(image,raw,det,{},[])
    assert len(det[0]['riderView']['people']) == 1
    assert det[0]['riderView']['countEvidence']['reason'] == 'unresolved_nearby_person'


def samples(times, color=(255,0,0), multiple=False):
    budget={}
    return [RegionSample(person(),'shirt',np.full((18,18,3),color,np.uint8),1.,budget,
                         (1,'shirt',0),time_ms=t,single_person=not multiple) for t in times]


def encoder_for(color, selective=True):
    calls=[];basis=np.eye(len(PROMPTS))
    def images(images):
        calls.append(len(images))
        return np.asarray([basis[PALETTE.index(color)] for _ in images])
    return RiderEncoder(SimpleNamespace(embed_prompts=lambda _:basis,embed_images=images),
                        selective_shirt_clip=selective,retain_diagnostics=True),calls


def test_stable_hsv_skips_repeat_clip_after_compatible_same_batch_audit():
    encoder,calls=encoder_for('blue');pending=samples((0,333,666))
    encoder.describe(pending)
    assert calls == [1]
    assert all(s[0]['shirtColorHsv'][0] == 'blue' for s in pending)
    assert [d['clipEncoded'] for d in encoder.last_diagnostics] == [True,False,False]


def test_selective_clip_is_not_enabled_by_default():
    encoder,calls=encoder_for('blue',selective=False)
    encoder.describe(samples((0,333,666)))
    assert calls == [3]
    assert all(d['clipEncoded'] for d in encoder.last_diagnostics)


def test_debug_retention_is_opt_in_and_does_not_change_predictions():
    encoder,calls=encoder_for('blue',selective=False)
    encoder.retain_diagnostics=False
    pending=samples((0,333,666));encoder.describe(pending)
    assert calls == [3] and encoder.last_diagnostics == []
    assert all(p[0]['shirtColor'][0] == 'blue' for p in pending)


def test_conflicting_clip_audit_encodes_deferred_crops_and_keeps_unknown():
    encoder,calls=encoder_for('green');pending=samples((0,333,666))
    encoder.describe(pending)
    assert calls == [1,2]
    assert all(d['clipEncoded'] for d in encoder.last_diagnostics)
    history=[(t,view([sample[0]])) for t,sample in zip((0,333,666),pending)]
    assert 'shirtColor' not in summarize('motorcycle',{'motorcycle':history},'ltr','moving')['people'][0]


def test_neutrals_multiple_people_and_time_gaps_always_reaudit():
    for pending in [samples((0,333),color=(255,255,255)), samples((0,333),multiple=True), samples((0,3000))]:
        encoder,calls=encoder_for('blue');encoder.describe(pending)
        assert calls == [2]


def test_helmet_regions_are_never_skipped_by_shirt_policy():
    encoder,calls=encoder_for('blue');budget={}
    pending=[RegionSample(person(),'head',np.zeros((18,18,3),np.uint8),1.,budget,(1,'head',0),time_ms=t,single_person=True)
             for t in (0,333,666)]
    encoder.describe(pending)
    assert calls == [3]
    assert all(d['clipEncoded'] for d in encoder.last_diagnostics)
