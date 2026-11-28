import random
from config import Config
from benchmark.mock import MockBenchmark
from benchmark.architecture import Architecture, OPS
from search.core import SearchCore
from heuristics.llhs import h3,h4,h6

def test_substitution_no_extra_random_draws():
    a=Architecture((OPS[0],)*6)
    for fn in (h3,h4,h6):
        r1=random.Random(7); r2=random.Random(7); trace={}
        assert fn(a,a,r1)==fn(a,a,r2,trace)
        assert r1.getstate()==r2.getstate()

def test_random_fallback_trace():
    c=SearchCore(MockBenchmark(),Config(seed=0)); a=Architecture((OPS[0],)*6)
    candidate=c.unique_candidate(0,a,a,max_attempts=0)
    assert c.last_candidate_trace['random_fallback']==1
    assert c.last_candidate_trace['executed_llh']=='random_unseen'
    assert (candidate.ops,c.c.dataset) not in c.cache
