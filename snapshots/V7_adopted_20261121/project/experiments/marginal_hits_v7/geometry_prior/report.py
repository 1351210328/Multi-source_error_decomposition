from pathlib import Path
from collections import defaultdict
import json
import numpy as np
H=Path(__file__).resolve().parent

def main():
 with np.load(H/'development_scene_counts.npz',allow_pickle=False) as z:
  ids=z['sid'];TYPE=z['model'];gg=z['profile'];nn=z['rows'];counts=z['hits'];budgets=z['budget'];angle=z['pose_hits'];an=z['pose_count'][:,0]
 uniq=np.unique(ids);index={v:i for i,v in enumerate(uniq)};g=defaultdict(list)
 d=np.zeros(len(uniq));den=np.zeros(len(uniq))
 for sid in uniq:
  m=ids==sid;k=index[sid];g[str(TYPE[m][0])].append(k)
  n=nn[m].sum();hs=counts[m].sum((0,2,3));d[k]=hs[1]-hs[0];den[k]=12*n
 rng=np.random.default_rng(731098);w=np.zeros((4000,len(d)),np.int32)
 for ix in g.values():w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(w))
 ci=np.quantile((w@d)/(w@den)*100,[.025,.975]).tolist()
 r=json.loads((H/'results.json').read_bytes())['development'];ls=['# 隐藏机械参数的高斯后验开发结果','',
 f"固定世界坐标位置容差为 0.158004 mm。训练以 3,013 个安装拟合先验和修正系数，另外 433 个安装共 865,685 行在六个支持预算下分别进入开发查询。分母为 62,329,320 次来源／坐标判断。v6 命中 42,403,198 次，后验模型命中 42,742,185 次。从 68.0309% 提高到 68.5748%，按型号分层整安装重采样的差值 95% 区间为 [{ci[0]:.3f}, {ci[1]:.3f}] 个百分点。", '',
 '|支持记录|v6 合并命中|机械后验合并命中|v6 命中数|机械后验命中数|','|---:|---:|---:|---:|---:|']
 for b,v in r['by_budget'].items():
  h=np.array(v['count']).sum((1,2));ls.append(f"|{b}|{v['pooled'][0]*100:.3f}%|{v['pooled'][1]*100:.3f}%|{h[0]:,}|{h[1]:,}|")
 ls+=['','|开发字段组合|v6 合并命中|机械后验合并命中|安装|关节|负载|未知|','|---|---:|---:|---:|---:|---:|---:|']
 for k,v in r['by_profile'].items():
  vals=[*v['pooled'],*v['per_source'][1]];ls.append('|'+'|'.join([k,*[f'{100*a:.3f}%' for a in vals]])+'|')
 ls+=['','|机械参数有缺失的子集|查询记录数|v6 合并命中|机械后验合并命中|','|---|---:|---:|---:|']
 for k,nm in [('pose_observed','至少 4 条支持姿态可观测'),('pose_sparse_or_missing','支持姿态可观测少于 4 条')]:
  for group in ['all','mixed','scene_hidden','position_only']:
   if group in r[k]:
    v=r[k][group];ls.append(f"|{nm}，{group}|{v['rows']:,}|{100*v['pooled'][0]:.3f}%|{100*v['pooled'][1]:.3f}%|")
 ls+=['','每条公开查询直接复用 v6 的总预测与姿态预测。训练／开发筛选使用已有缓存的浮点来源残差和公开计算的物理方向。候选发布程序使用双精度后验，来源再转回原模型精度。candidate/verification.json 保存逐值总量检查、来源闭合及缓存和公开前向的最大差异。上述数字来自开发评价。']
 (H/'高斯后验开发结果.md').write_text('\n'.join(ls)+'\n')
 (H/'development_interval.json').write_text(json.dumps({'pooled_delta_pp':100*d.sum()/den.sum(),'paired_stratified_installation_interval_pp':ci,'replicates':4000,'scene_count':len(uniq)},indent=2)+'\n')
 print(ci)
if __name__=='__main__':main()
