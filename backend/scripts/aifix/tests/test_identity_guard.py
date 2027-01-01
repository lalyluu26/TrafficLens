import pickle

import cv2
import numpy as np
import supervision as sv

from aifix_overlay import patches
from trafficlens.ai.tracking_guard import IdentityGuard, compare, profile


class PassThrough:
    def update(self,detections,**kwargs): return detections


def test_short_occlusion_with_changed_texture_requires_an_unambiguous_path():
    stable = dict(chroma=np.array([1.]),neutral=np.array([1.]),spatial=np.array([1.]),
                  texture=np.array([1.,0]),coverage=.5,pixels=300)
    side = dict(stable,texture=np.array([0.,1.]))
    for competing in (False,True):
        g=IdentityGuard(fps=5)
        for i in range(3):
            for key in ([1,2] if competing else [1]):
                x=100+40*i
                y=110+8*key
                g.assign(key,(x,y,x+40,y+30),3,.8,stable,i/5,(900,600),{1,2})
        before=g.records[1]['public']
        after=g.assign(1,(260,118,300,148),3,.6,side,.8,(900,600),{1})
        assert (before == after) == (not competing)


def test_pass_through_parked_bike_does_not_inherit_its_id():
    g=IdentityGuard(fps=5)
    start=dict(chroma=np.array([1.]),neutral=np.array([1.]),spatial=np.array([1.]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    for i,box in enumerate([(350,345,390,375)]*3+[(320,340,395,385)]):
        parked=g.assign(1,box,3,.8,start,i/5,(960,540),{1})
    passing=g.assign(1,(294,350,345,382),3,.85,dict(start,texture=np.array([0.,1.])),.8,(960,540),{1})
    assert parked != passing


def emit(tracker,second,box,cls=3,confidence=.95,color=(20,30,180)):
    image=np.full((300,400,3),100,np.uint8)
    x,y,r,b=map(int,box); image[y:b,x:r]=color
    patches.CURRENT_FRAME['image']=image
    return tracker.update(sv.Detections(xyxy=np.array([box],np.float32),
        class_id=np.array([cls]),confidence=np.array([confidence]),tracker_id=np.array([44])),
        timestamp=second).tracker_id.item()


def test_confident_incompatible_class_splits_even_when_inner_id_stays_same():
    t=patches.SplittingTracker(PassThrough(),.8,fps=1)
    first=emit(t,0,(100,100,160,180))
    assert emit(t,1,(102,101,162,181),cls=2)!=first
    assert t._guard.events[-1]['reason']=='confident_class_change'


def test_low_confidence_class_flicker_and_lighting_do_not_split_stationary_object():
    t=patches.SplittingTracker(PassThrough(),.8,fps=3)
    a=emit(t,0,(100,100,160,180))
    assert emit(t,1/3,(102,100,162,180),cls=2,confidence=.4)==a
    assert emit(t,2/3,(100,100,160,180),color=(20,180,180))==a


def test_timeout_is_checked_even_for_reused_inner_id_and_survives_pickle():
    t=patches.SplittingTracker(PassThrough(),.8,fps=1)
    a=emit(t,0,(100,100,160,180))
    t=pickle.loads(pickle.dumps(t))
    assert emit(t,3,(100,100,160,180))!=a


def test_exit_prediction_requires_actual_outward_motion_and_missing_observations():
    t=patches.SplittingTracker(PassThrough(),.8,fps=3)
    a=emit(t,0,(300,100,350,180))
    assert emit(t,1/3,(345,100,395,180))==a
    assert emit(t,2,(300,100,350,180))!=a
    assert t._guard.events[-1]['reason']=='predicted_exit_after_gap'


def test_short_occlusion_with_consistent_motion_is_retained():
    t=patches.SplittingTracker(PassThrough(),.8,fps=3)
    a=emit(t,0,(100,100,160,180))
    assert emit(t,1/3,(110,100,170,180))==a
    assert emit(t,1,(130,100,190,180))==a


def test_neutral_pixels_do_not_vote_for_red_hue():
    gray=np.full((30,30,3),120,np.uint8)
    red=gray.copy(); red[3:27,3:27]=(0,0,220)
    blue=gray.copy(); blue[3:27,3:27]=(220,0,0)
    a,b=profile(red,(0,0,30,30)),profile(blue,(0,0,30,30))
    assert compare(a,a)['score']>.99
    assert compare(a,b)['chroma']<.05 and compare(a,b)['score']<.8
    assert profile(gray,(0,0,2,2)) is None


def test_following_vehicle_recovers_its_identity_when_byte_id_is_taken_from_exiting_vehicle():
    g=IdentityGuard(fps=1)
    appearance=profile(np.full((60,60,3),(20,30,180),np.uint8),(0,0,60,60))
    present={10,11}
    first=g.assign(10,(20,100,80,150),2,.95,appearance,0,(400,300),present)
    following=g.assign(11,(140,100,200,150),2,.95,appearance,0,(400,300),present)
    assert g.assign(10,(0,100,50,150),2,.95,appearance,1,(400,300),present)==first
    assert g.assign(11,(100,100,160,150),2,.95,appearance,1,(400,300),present)==following
    assert g.assign(10,(60,100,120,150),2,.95,appearance,2,(400,300),{10})==following
    assert g.events[-1]['joinedFrom']==11


def test_short_interval_box_shape_jitter_preserves_color_and_motion_identity():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    second=dict(first,texture=np.array([0.,1.]))
    g=IdentityGuard(fps=5)
    a=g.assign(44,(100,100,140,180),3,.95,first,0,(400,300),{44})
    # Body/occlusion box changes its aspect and pixel layout within 200 ms.
    assert g.assign(44,(110,125,160,175),3,.95,second,.2,(400,300),{44})==a
    # At low resolution even nonoverlapping boxes can agree with the motion history.
    assert g.assign(44,(175,125,225,175),3,.95,first,.4,(400,300),{44})==a
    # A confident incompatible class still ends that identity.
    assert g.assign(44,(175,125,225,175),2,.95,first,.6,(400,300),{44})!=a


def test_one_second_motion_history_survives_crop_texture_change_without_box_overlap():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    changed=dict(first,texture=np.array([-.2,np.sqrt(.96)]))
    assert .55<compare(first,changed)['score']<.8
    g=IdentityGuard(fps=1)
    a=g.assign(44,(100,100,140,180),3,.95,first,0,(500,300),{44})
    assert g.assign(44,(140,100,180,180),3,.95,first,1,(500,300),{44})==a
    assert g.assign(44,(180,100,220,180),3,.95,changed,2,(500,300),{44})==a


def test_motion_continuity_does_not_hide_severe_appearance_or_class_conflicts():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    different=dict(first,chroma=np.array([0.,1]),spatial=np.array([0.,1]),texture=np.array([-1.,0]))
    g=IdentityGuard(fps=1)
    a=g.assign(44,(100,100,140,180),3,.95,first,0,(500,300),{44})
    assert g.assign(44,(140,100,180,180),3,.95,first,1,(500,300),{44})==a
    assert g.assign(44,(180,100,220,180),3,.95,different,2,(500,300),{44})!=a


def test_motion_continuity_does_not_bridge_a_large_unexplained_jump():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    changed=dict(first,texture=np.array([-.2,np.sqrt(.96)]))
    g=IdentityGuard(fps=1)
    a=g.assign(44,(100,100,140,180),3,.95,first,0,(700,300),{44})
    assert g.assign(44,(140,100,180,180),3,.95,first,1,(700,300),{44})==a
    assert g.assign(44,(450,100,490,180),3,.95,changed,2,(700,300),{44})!=a


def test_four_wheel_cab_crop_preserves_coherent_motion_and_colour_layout():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    changed=dict(first,chroma=np.array([.82**2,1-.82**2]),spatial=np.array([.72**2,1-.72**2]),
                 texture=np.array([0.,1.]),coverage=.05)
    g=IdentityGuard(fps=5)
    identity=g.assign(9,(100,100,300,200),7,.95,first,0,(1000,600),{9})
    assert g.assign(9,(130,100,330,200),7,.95,first,.2,(1000,600),{9})==identity
    # Cab-only box loses body texture/coverage while colour and motion persist.
    assert g.assign(9,(255,100,395,200),7,.95,changed,.4,(1000,600),{9})==identity
    assert .55<g.events[-1]['features']['appearance']['score']<.7


def test_cab_crop_rule_does_not_keep_a_new_vehicle_with_different_colour():
    first=dict(chroma=np.array([1.,0]),neutral=np.array([1.,0]),spatial=np.array([1.,0]),
               texture=np.array([1.,0]),coverage=.5,pixels=300)
    changed=dict(first,chroma=np.array([0.,1]),spatial=np.array([.72**2,1-.72**2]),
                 texture=np.array([0.,1.]),coverage=.05)
    g=IdentityGuard(fps=5)
    identity=g.assign(9,(100,100,300,200),7,.95,first,0,(1000,600),{9})
    assert g.assign(9,(130,100,330,200),7,.95,first,.2,(1000,600),{9})==identity
    assert g.assign(9,(255,100,395,200),7,.95,changed,.4,(1000,600),{9})!=identity
