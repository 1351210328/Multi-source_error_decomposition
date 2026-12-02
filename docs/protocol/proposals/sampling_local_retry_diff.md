# 未启用的局部尝试上限补丁

以下仅为可审查差异；原生产代码尚未修改。默认值32不变，独立修复入口将另行显式传入256并记录recovery_provenance。

```diff
--- a/docs/geu_v5/geu_v5/sampling.py
+++ b/docs/geu_v5/geu_v5/sampling.py
@@ -66,7 +66,7 @@
     return fit.x,residual(fit.x)


-def generate(chain,bounds,modes,seed,valid,torque_score):
+def generate(chain,bounds,modes,seed,valid,torque_score, *, local_attempt_limit=32):
     """Return exact observed quotas or explicit partial result with rejection counts.

     valid(q) must return one Boolean per candidate. In production it includes
@@ -100,7 +100,7 @@
     anchors=np.array(xs)
     for parent in rng.permutation(len(anchors))[:25]:
         accepted=0
-        for _ in range(32):
+        for _ in range(local_attempt_limit):
             move=rng.normal(size=6)
             move*=rng.uniform(.003,.017)/np.max(np.abs(move))
             q=anchors[parent]+move*span
```
