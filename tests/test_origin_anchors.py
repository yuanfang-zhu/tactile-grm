import unittest
from types import SimpleNamespace
import numpy as np
import pyarrow as pa
from tactile_grm.origin_data import OriginPairs


class ReferenceTests(unittest.TestCase):
    def fixture(self):
        data=OriginPairs.__new__(OriginPairs)
        data.table=pa.Table.from_pylist([dict(pair_type='cross_hard',task_index=7,
            reference_episode_id=99,before_episode_id=1,before_frame=20,
            after_episode_id=2,after_frame=30,hop=.5)])
        reference=dict(task_index=7,n_frames=100,s0_frame=4,sM_frame=95)
        def visual(episode,frame):
            self.assertIs(episode,reference)
            return [dict(view='observation.images.head_right',identity=('right',frame)),
                    dict(view='observation.images.head_left',identity=('left',frame))]
        data.reader=SimpleNamespace(episodes={99:reference},tasks={'7':'Move object'},_visual=visual)
        data._image=lambda view:view['identity']
        data._state=lambda episode,frame:(episode,frame)
        return data

    def test_reference_endpoints_are_independent_of_query_and_view_order(self):
        record=self.fixture()[0]
        self.assertEqual(record['s0_image'],('left',4))
        self.assertEqual(record['sm_image'],('left',95))
        self.assertEqual(record['p'],(1,20))
        self.assertEqual(record['q'],(2,30))

    def test_wrong_reference_task_is_rejected(self):
        data=self.fixture()
        data.reader.episodes[99]['task_index']=8
        with self.assertRaisesRegex(ValueError,'Reference task'):
            data[0]

    def test_query_state_keeps_exactly_one_head_left_view(self):
        data=OriginPairs.__new__(OriginPairs)
        state=dict(
            P_t=dict(hand_joints_camera_m=np.zeros((2,21,3),np.float32),
                     hand_wrist_rotation_camera=np.zeros((2,3,3),np.float32),
                     hand_mask=np.ones(2,bool)),
            T_mask=np.ones((7,2,5),bool),T_t=np.ones((7,2,5),np.float32),
            V_t=[dict(view='observation.images.head_right',identity='right'),
                 dict(view='observation.images.head_left',identity='left')])
        data.reader=SimpleNamespace(state=lambda episode,frame:state)
        data._image=lambda view:view['identity']
        self.assertEqual(data._state(1,2)['image'],'left')
        state['V_t'].append(dict(view='observation.images.head_left',identity='duplicate'))
        with self.assertRaisesRegex(ValueError,'exactly one head_left'):
            data._state(1,2)
