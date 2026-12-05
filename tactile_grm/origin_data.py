"""Real pairs plus reference-episode START/END images, isolated by split."""
import json
import sys
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import Dataset
from .config import load_project_paths
BAD_ZERO = {1070748,1081232,1170102,1170103,1179955,1179956,1496316,1536591}
CONTRIBUTORS = ['reference_episode_id','before_episode_id','after_episode_id',
                'target_episode_id','donor_episode_id']


class OriginPairs(Dataset):
    def __init__(self, manifest, split, limit=None, dataset_root=None):
        self.base = Path(dataset_root) if dataset_root else load_project_paths().origin_dataset
        self.manifest = str(manifest)
        self.split = split
        self.table = pq.read_table(manifest)
        if limit is not None:self.table = self.table.slice(0,limit)
        if not len(self.table):raise ValueError('Empty manifest')
        if set(self.table['split'].to_pylist()) != {split}:raise ValueError('Wrong manifest split')
        assignments=json.loads((self.base/'split_definition.json').read_text())
        allowed=set(assignments[split])
        for col in CONTRIBUTORS:
            if col not in self.table.column_names:continue
            ids=set(self.table[col].to_pylist())-{-1,None}
            if not ids <= allowed:raise ValueError(f'Cross-split contributor: {col}')
        if 'kind' in self.table.column_names:
            for kind,pid in zip(self.table['kind'].to_pylist(),self.table['pair_id'].to_pylist()):
                if kind == 'mismatch_zero' and pid in BAD_ZERO:
                    raise ValueError('Degenerate zero pair in manifest')
        p=self.table['phi_before'].to_numpy();q=self.table['phi_after'].to_numpy()
        expected=np.divide(q-p,np.where(q>=p,1-p,p),out=np.zeros_like(p),where=p!=q)
        if not np.isfinite(expected).all() or not np.allclose(expected,self.table['hop'].to_numpy(),atol=2e-5):
            raise ValueError('Hop label audit failed')
        self.reader=None
        self.captures=OrderedDict()

    def __len__(self):return len(self.table)

    def _initialize_reader(self):
        sys.path.insert(0,str(self.base/'scripts'))
        from reader import PairDataset
        # Existing NPZ masks are authoritative, including boundary padding.
        extended = {"mismatch_replace", "mismatch_zero", "hard_visual"}
        if extended.intersection(self.table["pair_type"].unique().to_pylist()):
            root = load_project_paths().tactile_dataset
            if (root / "base").resolve() != self.base.resolve():
                raise ValueError("Extended pairs and episode states use different base datasets")
            sys.path.insert(0, str(root / "scripts"))
            from extended_reader import ExtendedPairDataset
            self.reader = ExtendedPairDataset(root, kind="hard_visual", decode_images=False,
                                              exclude_degenerate=False)
        else:
            self.reader=PairDataset(self.base,decode_images=False)
        # Decode a maximum of 128 episode arrays per worker in memory.
        from functools import lru_cache
        original=self.reader._states.__wrapped__
        self.reader._states=lru_cache(maxsize=128)(lambda eid:original(self.reader,eid))
        cv2.setNumThreads(1)

    def _image(self,view):
        path=view['path']
        if path in self.captures:
            cap=self.captures.pop(path)
        else:
            # Prevent FFmpeg spawning one decode thread per CPU for every stream.
            if hasattr(cv2,'CAP_PROP_N_THREADS'):
                cap=cv2.VideoCapture(path,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            else:cap=cv2.VideoCapture(path)
        self.captures[path]=cap
        if len(self.captures)>8:
            _,old=self.captures.popitem(last=False);old.release()
        cap.set(cv2.CAP_PROP_POS_FRAMES,view['frame_index'])
        ok,image=cap.read()
        if not ok:raise RuntimeError(f'Cannot decode {path} frame {view["frame_index"]}')
        return Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))

    def _state(self,eid,frame):
        return self._format_state(self.reader.state(eid,frame))

    def _format_state(self,state):
        pose=state['P_t']
        mask=state['T_mask'].reshape(7,2,5)
        # Pre-mask individual channels before per-hand validity conversion.
        forces=np.where(mask,state['T_t'].reshape(7,2,5),0).astype(np.float32)
        left = [view for view in state['V_t'] if view['view'].split('.')[-1] == 'head_left']
        if len(left) != 1:
            raise ValueError('State requires exactly one head_left view')
        return dict(image=self._image(left[0]),
                    joints_3d=pose['hand_joints_camera_m'],
                    wrist_rotation_matrix=pose['hand_wrist_rotation_camera'],
                    detected=pose['hand_mask'],force_values=forces,force_valid=mask.any(-1))

    def __getitem__(self,index):
        if self.reader is None:self._initialize_reader()
        row=self.table.slice(int(index),1).to_pylist()[0]
        if row['pair_type'] not in ('standard','cross_easy','cross_hard','hard_visual',
                                    'mismatch_replace','mismatch_zero'):
            raise ValueError(f"Unsupported pair type: {row['pair_type']}")
        reference = self.reader.episodes[row['reference_episode_id']]
        if str(reference['task_index']) != str(row['task_index']):
            raise ValueError('Reference task differs from query task')
        def anchor(frame):
            views = self.reader._visual(reference, frame)
            left = [view for view in views if view['view'].split('.')[-1] == 'head_left']
            if len(left) != 1:
                raise ValueError('Reference requires exactly one head_left view')
            return self._image(left[0])
        if row['pair_type'] in ('mismatch_replace','mismatch_zero'):
            query = self.reader.materialize(row)
            p = self._format_state(query['s_before'])
            q = self._format_state(query['s_after'])
        else:
            p = self._state(row['before_episode_id'],row['before_frame'])
            q = self._state(row['after_episode_id'],row['after_frame'])
        return dict(task=self.reader.tasks[str(row['task_index'])],
                    s0_image=anchor(reference.get('s0_frame',0)),
                    sm_image=anchor(reference.get('sM_frame',reference['n_frames']-1)),
                    p=p,q=q,hop=row['hop'])
