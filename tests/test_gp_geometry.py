import tempfile
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from docs.geu_v5_2.random_field import Field, coordinates, kernel_matrix
from src.models.ger_probability.geometry import amplitude, describe
from src.models.ger_probability.crossfit import kernel_for
from src.models.ger_probability import Estimator, centers, condition, Stats
from src.models.ger_v0.model import Model, FeatureScale
from src.models.ger_v0.probability import Kernel
from test_innovation_probability import dense, fixture, specification


def rule():
    return dict(mean=[0.,0.],std=[1.,1.],lo=[-4.,-4.],hi=[2.,2.],
                bias=np.log([.6,.0001]).tolist(),coef=[[.3,0.],[0.,0.]])


class GPGeometry(unittest.TestCase):
    def test_production_distance(self):
        rng=np.random.default_rng(43)
        low=-np.arange(1,7)
        span=2*np.arange(1,7)
        q=rng.uniform(low,low+span,(64,6))
        ell=np.linspace(.3,.6,6)
        modes=("finite",)*6
        spec=Field("matern32", tuple(ell), tuple(map(tuple,np.eye(6))))
        u=coordinates(q,np.column_stack([low,low+span]),modes)
        k=Kernel(ell,.3,np.ones(6))
        actual=k.spatial(q/span,q/span)
        assert_allclose(actual,kernel_matrix(u,modes,spec),atol=1e-13)
        order=rng.permutation(6)
        assert_allclose(actual,replace(k,length=ell[order]).spatial(u[:,order],u[:,order]))
        assert_allclose(k.paired(u[:10],u[10:20]),actual[:10,10:20].diagonal())
        isotropic=Kernel(.4,.3,np.ones(6))
        assert_allclose(isotropic.spatial(u,u),replace(isotropic,length=np.full(6,.4)).spatial(u,u))
        np.linalg.cholesky(actual)

    def test_units_visibility_and_roundtrip(self):
        base,request,_,_=fixture()
        geometry=dict(amplitude=rule(),span_prior=[2.]*6,effective_span=True,span_uncertainty=.18)
        m=Model(FeatureScale(np.zeros(3),np.ones(3)),np.zeros((1,12)),np.ones(6),
                replace(base.visible_kernel,length=np.linspace(.2,.5,6)),base.hidden_kernel,
                base.shared_error,base.row_error,dict(visible=geometry,hidden=geometry))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"gp.npz"
            m.save(path)
            loaded=Model.load(path)
            assert_allclose(m.visible_kernel.length,loaded.visible_kernel.length)
            self.assertEqual(m.geometry,loaded.geometry)
        hidden,span=kernel_for(m,request)
        self.assertGreater(hidden.spread,0)
        self.assertTrue(np.all(span>0))
        robot=replace(request.robot,limits=np.tile([-4.,5.],(6,1)))
        visible,visible_span=kernel_for(m,replace(request,robot=robot))
        assert_allclose(visible_span,9.)
        self.assertEqual(visible.spread,0.)
        sd=np.array([amplitude(rule(),[x,x]) for x in (-2.,0.,1.)])
        self.assertTrue((np.diff(sd[:,0])>0).all())
        assert_allclose(sd[:,3:],.0001)

    def test_request_scaled_dense_and_estimator(self):
        base,request,ge,r=fixture()
        geom=dict(amplitude=rule(),span_prior=[2.]*6,effective_span=True,span_uncertainty=.1)
        base.geometry=dict(hidden=geom)
        base.hidden_kernel=replace(base.hidden_kernel,length=np.linspace(.4,.8,6))
        k,span=kernel_for(base,request)
        # Keep raw commands for the X6b hash groups; absorb public span in the reference kernel.
        k=replace(k,length=k.length*span)
        from types import SimpleNamespace
        ref=SimpleNamespace(**dict(vars(base),hidden_kernel=k))
        for mode in ("X6a","X6b"):
            st=specification(ref,len(ge),mode,"C")
            units=replace(st,bias=st.bias/k.scale,variance=st.variance/k.scale[::3,None]**2,normalized=True)
            episode=condition(base,request,ge,np.zeros((len(request.query),12)),units,mode)
            for task in ("A","B"):
                m,c=dense(ref,request,ge,st,task)
                field=episode.predict(task).field
                assert_allclose(m,field.mean.ravel(),atol=1e-10)
                assert_allclose(c,field.covariance(),atol=1e-10)
            est=Estimator(mode)
            est.add(base,request,ge,ge+.1,r)
            self.assertTrue(est.fit(base)[len(ge)].normalized)

    def test_512_rows_share_a_request_law(self):
        base,request,ge,r=fixture(512)
        base.geometry={"hidden":dict(amplitude=rule(),span_prior=[2.]*6,
                                     effective_span=True,span_uncertainty=.15)}
        base.hidden_kernel=replace(base.hidden_kernel,length=np.linspace(.4,.8,6))
        for mode in ("X6a","X6b"):
            estimator=Estimator(mode)
            estimator.add(base,request,ge,ge+np.tile(r,(1,2))*.05,r)
            stats=estimator.fit(base)[512]
            episode=condition(base,request,ge,np.zeros((len(request.query),12)),stats,mode)
            for task in ("A","B"):
                field=episode.predict(task).field
                np.linalg.cholesky(field.covariance())
                self.assertTrue(np.isfinite(field.logpdf(np.zeros_like(field.mean))))
                assert_allclose(field.covariance_pairs(np.array([[0,1]]))[0],
                                field.covariance()[:6,6:12])
