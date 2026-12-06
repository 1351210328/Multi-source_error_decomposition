"""Public geometry and projective consistency of both conditional random-field tasks."""
from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.models.ger_probability.geometry import CANONICAL, amplitude, size_features
from src.models.ger_probability.crossfit import kernel_for
from src.models.ger_probability import condition
from src.models.ger_v0.public import BUDGETS, Robot
from src.models.ger_v0.data import VIEWS
from test_gp_geometry import rule
from test_innovation_probability import fixture, specification
from tests.test_neural import fixture as robot_fixture


class A2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = robot_fixture()[0].grid

    def prepared(self,n=12):
        base,r,ge,_ = fixture(n)
        cfg=dict(descriptor=CANONICAL,amplitude=rule(),population_scale=[.8]*3+[.0001]*3,
                 span_prior=[2.]*6,span_uncertainty=.12)
        base.geometry=dict(hidden=cfg,visible=cfg)
        return base,r,ge

    def test_budget_load_and_view_invariance(self):
        base,r,_=self.prepared(512)
        for view in VIEWS:
            robot=Robot.from_public(self.grid.robot_view(view))
            feature=size_features(robot)
            if view in ("native","no_physical"):
                self.assertIsNone(feature)
                expected=base.geometry["hidden"]["population_scale"]
            else:
                self.assertEqual(feature,size_features(Robot.from_public(self.grid.robot_view("full"))))
                expected=amplitude(rule(),feature)
            for n in BUDGETS:
                support=tuple(replace(row,mass=np.array(100.),com=np.ones(3)) for row in r.support[:n])
                kernel,_=kernel_for(base,replace(r,support=support,robot=robot))
                assert_array_equal(kernel.scale,expected)
                self.assertTrue((kernel.scale>0).all())

    def test_query_projection(self):
        base,r,ge=self.prepared()
        for view in VIEWS:
            robot=Robot.from_public(self.grid.robot_view(view))
            observations = tuple(replace(o,orientation=None) for o in r.observations) if view=="no_orientation" else r.observations
            request=replace(r,robot=robot,observations=observations)
            for mode in ("X6a","X6b"):
                stats=replace(specification(base,12,mode,"C"),normalized=True,
                              visible_limits=robot.limits is not None)
                def predict(req):
                    return condition(base,req,ge,np.zeros((len(req.query),12)),stats,mode)
                full=predict(request)
                for ids in (np.arange(3),np.arange(3,11)):
                    req=replace(request,query_q=request.query_q[ids],
                                query=tuple(request.query[2*i+j] for i in ids for j in (0,1)),
                                indices=np.repeat(np.arange(len(ids)),2))
                    part=predict(req)
                    for task in "AB":
                        field=full.predict(task).field
                        sub=part.predict(task).field
                        assert_allclose(field.mean[ids],sub.mean,rtol=1e-11,atol=1e-13)
                        assert_allclose(field.covariance(ids),sub.covariance(),rtol=1e-11,atol=1e-13)
                        np.linalg.cholesky(sub.covariance())

    def test_no_hidden_cache_recovery(self):
        base,r,_=self.prepared()
        available=Robot.from_public(self.grid.robot_view("full"))
        self.assertIsNotNone(size_features(available))
        for view in ("native","no_physical"):
            masked=Robot.from_public(self.grid.robot_view(view))
            self.assertIsNone(size_features(masked))
            k,_=kernel_for(base,replace(r,robot=masked))
            assert_array_equal(k.scale,base.geometry["hidden"]["population_scale"])
