import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from scene_graph import graph_inputs
from graph_available_baselines import canonical_graph_vector


class CanonicalTests(unittest.TestCase):
    def test_node_reordering_preserves_full_vector(self):
        rng=np.random.default_rng(8)
        p=rng.uniform(10,500,(5,6,2)); p[0,0]=np.nan
        b=rng.uniform(10,500,(5,2))
        reordered=np.stack([frame[rng.permutation(6)] for frame in p])
        np.testing.assert_allclose(canonical_graph_vector(graph_inputs(p,b)),
                                   canonical_graph_vector(graph_inputs(reordered,b)))

    def test_frame_order_is_retained(self):
        rng=np.random.default_rng(8)
        p=rng.uniform(10,500,(5,6,2)); b=rng.uniform(10,500,(5,2))
        a=canonical_graph_vector(graph_inputs(p,b)); z=canonical_graph_vector(graph_inputs(p[::-1],b[::-1]))
        self.assertFalse(np.allclose(a,z))
        self.assertEqual(a.size,5*349)

    def test_identity_links_are_not_silently_lost(self):
        p=np.ones((5,6,2)); b=np.ones((5,2))
        with self.assertRaises(ValueError):
            canonical_graph_vector(graph_inputs(p,b,identity_links=np.ones((5,6))))


if __name__=='__main__': unittest.main()
