import numpy as np
import pytest
import torch

from offline.v5_value_refine import corrected_logits, fit_head, folds, predict, unique_roots
from offline.v5_value_refine_report import paired_gain


def test_context_head_learns_a_signal_that_base_logit_cannot_express():
    x = np.tile([[-1.,1.],[1.,-1.]],(32,1))
    logits = np.zeros(len(x))
    target = (x[:,0]>0).astype(float)
    head = fit_head(x,logits,target,'context_0.1')
    p = predict(x,logits,head)
    assert ((p-target)**2).mean() < 0.25
    assert p[1] > p[0]
    # Search's float32 batch path can consume exactly the same saved correction.
    actual = corrected_logits(torch.from_numpy(x).float(),torch.zeros(len(x)),head).sigmoid()
    np.testing.assert_allclose(actual.numpy(),p,atol=1e-6)


def test_whole_roster_stays_together_across_training_validation_folds():
    groups = [('a',),('b',),('a',),('c',),('b',),('d',)]
    k = folds(groups,count=4)
    assert k[0]==k[2]
    assert k[1]==k[4]
    assert len(set(k))==4


def test_novel_filter_rejects_either_observation_already_seen():
    rows = [{'observation_hashes':['a','b']}, {'observation_hashes':['c','d']},
            {'observation_hashes':['d','e']}, {'observation_hashes':['f','g']}]
    assert unique_roots(rows, ['a']).tolist() == [False,True,False,True]


def test_paired_brier_gain_keeps_both_seats_and_repeats_in_the_same_root():
    raw = np.full((2,2),0.5)
    p = np.array([[0.2,0.8],[0.8,0.2]])
    y = np.array([[[0,0],[1,1]],[[1,1],[0,0]]])
    result = paired_gain(raw,p,y,[['a'],['b']],bootstraps=20)
    assert result['gain'] == pytest.approx(0.21)
    assert result['better']==2
    assert result['ci95']==pytest.approx([0.21,0.21])
