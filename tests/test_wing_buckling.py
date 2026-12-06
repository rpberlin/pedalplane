"""Independent Euler-column benchmarks for global beam buckling."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_buckling import assemble,first_buckling_mode


class BucklingTests(unittest.TestCase):
    def uniform(self,count=32):
        L=3.; EI=700.; force=100.
        nodes=np.linspace(0,L,count+1)
        K,G=assemble(nodes,np.full(count,EI),np.full(count,force))
        return K,G,L,EI,force

    def test_fixed_free_matches_euler(self):
        K,G,L,EI,N=self.uniform()
        factor,_,residual=first_buckling_mode(K,G)
        expected=np.pi**2*EI/(4*L*L*N)
        self.assertAlmostEqual(factor/expected,1.,places=6)
        self.assertLess(residual,1e-6)

    def test_pinned_pinned_matches_euler(self):
        K,G,L,EI,N=self.uniform()
        factor,_,_=first_buckling_mode(K,G,fixed=(0,len(K)-2))
        self.assertAlmostEqual(factor/(np.pi**2*EI/(L*L*N)),1.,places=6)

    def test_fixed_fixed_matches_euler(self):
        K,G,L,EI,N=self.uniform(48)
        factor,_,_=first_buckling_mode(K,G,fixed=(0,1,len(K)-2,len(K)-1))
        self.assertAlmostEqual(factor/(4*np.pi**2*EI/(L*L*N)),1.,places=6)

    def test_load_scaling_and_lateral_spring(self):
        K,G,_,_,_=self.uniform()
        a,_,_=first_buckling_mode(K,G)
        b,_,_=first_buckling_mode(K,2*G)
        self.assertAlmostEqual(a/b,2.,places=7)
        supported=K.copy(); supported[-2,-2]+=1000.
        c,_,_=first_buckling_mode(supported,G)
        self.assertGreater(c,a)

    def test_no_compression_has_no_buckling_root(self):
        K,G,_,_,_=self.uniform()
        factor,_,_=first_buckling_mode(K,G*0)
        self.assertIsNone(factor)


if __name__=='__main__': unittest.main()
