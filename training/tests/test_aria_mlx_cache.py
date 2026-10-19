"""Pinned MLX call-contract regression; no claim of Metal execution on Linux."""
import unittest
import numpy as np
from training.aria_backend import AriaMLXSamplingModel


class CacheMaskModel:
    def __init__(self):
        self.calls=[]
    def eval(self):
        self.evaluated=True
    def setup_cache(self, batch_size, max_seq_len, dtype):
        self.mask=np.tril(np.ones((max_seq_len,max_seq_len),dtype=bool))
        self.values=np.zeros(max_seq_len,dtype=np.int64)
    def __call__(self,idxs,input_pos,offset,max_kv_pos=None,pad_idxs=None):
        # Same failing slice as pinned upstream Transformer.__call__.
        mask=self.mask[None,None,input_pos,:max_kv_pos+1]
        self.calls.append((max_kv_pos,offset))
        self.values[input_pos]=idxs[0]
        return np.where(mask,self.values[:max_kv_pos+1],0).sum(-1)


class MLXCacheBoundTests(unittest.TestCase):
    def test_prefill_and_decode_match_causal_cache_without_none_bound(self):
        model=CacheMaskModel()
        model.setup_cache(batch_size=1,max_seq_len=8,dtype=None)
        ids=np.array([[2,3,5]]);positions=np.arange(3)
        # Pinned sampler supplies these kwargs but omits max_kv_pos.
        with self.assertRaises(TypeError):
            model(idxs=ids,input_pos=positions,offset=positions[0],pad_idxs=None)
        wrapped=AriaMLXSamplingModel(model)
        wrapped.eval();self.assertTrue(model.evaluated)
        wrapped.setup_cache(batch_size=1,max_seq_len=8,dtype=None)
        prefill=wrapped(idxs=ids,input_pos=positions,offset=positions[0],pad_idxs=None)
        np.testing.assert_array_equal(prefill,[[[2,5,10]]])
        decode=wrapped(idxs=np.array([[7]]),input_pos=np.array([3]),offset=np.array(3),pad_idxs=None)
        np.testing.assert_array_equal(decode,[[[17]]])
        self.assertEqual(model.calls,[(2,0),(3,3)])
        self.assertTrue(all(type(bound) is int and type(offset) is int for bound,offset in model.calls))
        np.testing.assert_array_equal(ids,[[2,3,5]])

    def test_explicit_bound_preserved_and_invalid_positions_rejected(self):
        model=CacheMaskModel();wrapped=AriaMLXSamplingModel(model)
        wrapped.setup_cache(batch_size=1,max_seq_len=8,dtype=None)
        wrapped(np.array([[2]]),np.array([0]),np.array(0),max_kv_pos=np.array(2))
        self.assertEqual(model.calls,[(2,0)])
        for positions in [np.array([],dtype=int),np.array([[0]]),np.array([-1])]:
            with self.assertRaises(ValueError):wrapped(np.array([[1]]),positions,0)
        with self.assertRaises(ValueError):
            wrapped(np.array([[1]]),np.array([3]),3,max_kv_pos=2)


if __name__=='__main__':unittest.main()
