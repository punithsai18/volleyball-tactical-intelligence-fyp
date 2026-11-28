import unittest
import numpy as np
from offline_desktop.selection import on_court,polygon_pixels,match_roster,classification_ready,person_class_id,suppress_duplicates,shirt_histogram,same_shirt


class SelectionTests(unittest.TestCase):
    def test_court_excludes_official_outside_boundary(self):
        court=[(.2,.2),(.8,.2),(.95,.95),(.05,.95)]
        self.assertFalse(on_court([0,20,8,70],court,100,100))
        self.assertTrue(on_court([40,20,60,70],court,100,100))
        import itertools
        expected=polygon_pixels(court,100,100)
        for order in itertools.permutations(court):
            actual=polygon_pixels(order,100,100)
            self.assertEqual(set(map(tuple,expected)),set(map(tuple,actual)))
            self.assertTrue(on_court([40,20,60,70],order,100,100))
        for invalid in [[(.2,.2)]*4,[(.1,.1),(.9,.1),(.5,.9),(.5,.4)]]:
            with self.assertRaises(ValueError):polygon_pixels(invalid,100,100)

    def test_roster_selects_reviewed_teammates_not_confident_official(self):
        boxes=[[10*i,10,10*i+8,40] for i in range(6)]
        people=[dict(track_id=i+1,bbox=box,confidence=.5) for i,box in enumerate(boxes)]
        people.append(dict(track_id=99,bbox=[90,0,99,70],confidence=.99))
        roster=match_roster(boxes,people)
        self.assertEqual(set(roster.values()),set(range(1,7)));self.assertNotIn(99,roster.values())
        self.assertEqual(match_roster(boxes[:1],people),{0:1})
        with self.assertRaises(ValueError):match_roster([],people)

    def test_missing_team_is_not_classified(self):
        row=[0.,0.]+[1.,1.]*3+[np.nan,np.nan]*3
        self.assertFalse(classification_ready([row]*29))
        row=[0.,0.]+[1.,1.]*4+[np.nan,np.nan]*2
        self.assertTrue(classification_ready([row]*29))

    def test_detector_class_resolved_by_name(self):
        self.assertEqual(person_class_id({0:'ball',1:'player'}),1)
        self.assertEqual(person_class_id({0:'person'}),0)

    def test_duplicate_boxes_suppressed(self):
        rows=[dict(bbox=[1,1,10,20],confidence=.9),dict(bbox=[1,1,10,20],confidence=.5),dict(bbox=[30,1,40,20],confidence=.8)]
        self.assertEqual(len(suppress_duplicates(rows)),2)

    def test_cross_team_shirt_swap_is_rejected(self):
        red=np.full((100,100,3),(0,0,220),dtype=np.uint8);yellow=np.full((100,100,3),(0,220,220),dtype=np.uint8)
        a=shirt_histogram(red,[10,10,90,90]);b=shirt_histogram(yellow,[10,10,90,90])
        self.assertTrue(same_shirt(a,a));self.assertFalse(same_shirt(a,b))


if __name__=='__main__':unittest.main()
