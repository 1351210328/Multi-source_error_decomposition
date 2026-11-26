from pathlib import Path
import numpy as np,csv
from scipy.spatial.transform import Rotation as R
p=next(Path('../../sources').glob('03*/数据集/UR5_all.csv'))
rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
q,p,v=[np.asarray([[float(r[k]) for k in keys] for r in rows]) for keys in [list('123456'),list('xyz'),['TPC_Rx','TPC_Ry','TPC_Rz']]]
def fk(q, alpha5):
 q=np.asarray(q)*np.pi/180
 cum=np.tile(np.eye(4),(len(q),1,1))
 for i,(a,d,alpha) in enumerate(zip([0,-425,-392.25,0,0,0],[89.159,0,0,109.15,94.65,82.3],[90,0,0,90,alpha5,0])):
  t=q[:,i];c=np.cos(t);s=np.sin(t);ca=np.cos(np.deg2rad(alpha));sa=np.sin(np.deg2rad(alpha)); A=np.tile(np.eye(4),(len(q),1,1))
  A[:,0,0]=c;A[:,0,1]=-s*ca;A[:,0,2]=s*sa;A[:,0,3]=a*c
  A[:,1,0]=s;A[:,1,1]=c*ca;A[:,1,2]=-c*sa;A[:,1,3]=a*s
  A[:,2,0]=0;A[:,2,1]=sa;A[:,2,2]=ca;A[:,2,3]=d
  cum=cum@A
 return cum
for alpha5 in [90,-90]:
 T=fk(q,alpha5); p_fk=T[:,:3,3];A=T[:,:3,:3]
 err=np.linalg.norm(p-p_fk,axis=1)
 print('alpha5,first f/p',alpha5,p_fk[0],p[0],np.percentile(err,[0,50,100]))
 tool_offset=np.einsum('nji,nj->ni',A,p-p_fk)
 print('tool estimates',np.median(tool_offset,axis=0), np.std(tool_offset,axis=0))
 for label,rot in [('RV',R.from_rotvec(v)),('XYZ',R.from_euler('xyz',v)),('ZYX',R.from_euler('zyx',v)),('YXZ',R.from_euler('yxz',v))]:
  rel=R.from_matrix(A).inv()*rot
  print(label, np.percentile((rel.mean().inv()*rel).magnitude()*180/np.pi,[0,50,100]),rel.mean().as_rotvec())
