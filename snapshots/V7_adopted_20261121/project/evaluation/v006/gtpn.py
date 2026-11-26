"""Paper-1 GTPN reproduction for paired, support-budget UR5 comparisons."""
import argparse,hashlib,json,os,platform,sys,time
from pathlib import Path
import numpy as np
import torch
from env_check import environment
from torch import nn
from real_data import BASE, SEEDS, read_records, frozen_manifest, metrics
from real_data import describe, flange_fk, task_input

def vector_input(q, chain, offset):
    q=np.atleast_2d(q); n=len(q)
    offsets=[np.zeros(6)]
    for joint in range(6):
        offsets.extend(np.eye(6)[joint]*shift for shift in (-2,-1,1,2))
    limits=np.array(chain.fields["joint_limits_deg"])
    grid=np.clip(q[:,None,:]+np.array(offsets)[None,:,:],limits[:,0],limits[:,1])
    T=flange_fk(grid.reshape(-1,6),chain)
    position=(T[:,:3,3]+T[:,:3,:3]@offset).reshape(n,25,3)
    return np.deg2rad(q).astype("float32"),position.astype("float32")

class GTPN(nn.Module):
    def __init__(self):
        super().__init__()
        def embedding(dim):
            return nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128))
        self.xyz=embedding(3);self.angle=embedding(1)
        self.position_grid=nn.Parameter(torch.randn(1,25,128)*.02)
        self.position_joint=nn.Parameter(torch.randn(1,6,128)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,dropout=.3,batch_first=True),4,enable_nested_tensor=False)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(128,4,256,dropout=.3,batch_first=True),4)
        self.readout=nn.Linear(6*128,3)
    def forward(self,angle,position):
        memory=self.encoder(self.xyz(position)+self.position_grid)
        decoded=self.decoder(self.angle(angle[:,:,None])+self.position_joint,memory)
        return self.readout(decoded.flatten(1))

def run(code,seed,count,epochs,out, support_seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    device=torch.device('cpu')
    raw=read_records()[code];manifest=frozen_manifest()[code]
    ids=manifest['support_order'][str(support_seed)][:count] if count!=0 else manifest['partitions']['pool']
    dev=manifest['partitions']['development']
    y=np.array([raw[i]['y'] for i in ids],np.float32)
    mu=y.mean(0);scale=y.std(0).clip(.05)
    chain=describe(code)
    offset=np.array(task_input(code,ids,[],raw)["scene"]["robot_nominal"]["flange_to_tcp_m"])
    def pack(keys):return tuple(torch.from_numpy(t).to(device) for t in vector_input(np.array([raw[i]['q'] for i in keys]),chain,offset))
    x,geo=pack(ids); xd,gd=pack(dev)
    yd=np.array([raw[i]['y'] for i in dev])
    target=torch.as_tensor((y-mu)/scale,device=device)
    net=GTPN().to(device);pcount=sum(p.numel() for p in net.parameters())
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    out.mkdir(parents=True);started=time.monotonic()
    cfg={'seed':seed,'support_seed':support_seed,'support_ids':ids,'development_ids':dev,'epochs':epochs,'batch_size':32,'device':str(device),'parameter_count':pcount,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),'geometry_sha256':hashlib.sha256((BASE/'real_data.py').read_bytes()).hexdigest(),'robot':code,'flange_to_tcp_m':offset.tolist(),'kuka_xacro_sha256':chain.fields['kinematic_source_sha256'],'python':platform.python_version(),'torch':torch.__version__, 'numpy':np.__version__,'nominal_DH_note':'public KUKA nominal chain matched to command positions; R3330 offset obtained from support commands','transforms':'angles in rad, xyz in m, standardized targets using support only','decoder':'4 standard Transformer decoder blocks self+cross attention, learned joint embeddings, linear flattened readout'}
    cfg.update(environment())
    (out/'config.json').write_text(json.dumps(cfg,indent=1)+'\n')
    with (out/'epochs.jsonl').open('w') as log:
        for epoch in range(epochs):
            net.train();loss_sum=0.
            for ix in torch.randperm(len(ids)).split(32):
                val=net(x[ix],geo[ix])
                loss=nn.functional.mse_loss(val,target[ix])
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                optimizer.zero_grad();loss.backward();optimizer.step()
                loss_sum+=float(loss.detach())*len(ix)
            row={'epoch':epoch+1,'train_mse_standardized':loss_sum/len(ids),'lr':optimizer.param_groups[0]['lr'],'elapsed_s':time.monotonic()-started}
            schedule.step()
            if (epoch+1)%25==0 or epoch==epochs-1:
                net.eval()
                with torch.no_grad():pred=net(xd,gd).cpu().numpy()*scale+mu
                row['development']=metrics(yd,pred)
            print(json.dumps(row),file=log,flush=True)
        np.savez_compressed(out/'development.npz',ids=np.array(dev),truth=yd,pred=pred)
        torch.save({'state_dict':net.state_dict(),'target_mu':mu.tolist(),'target_scale':scale.tolist()},out/'weights.pt')
        (out/'finished.json').write_text(json.dumps(row)+'\n')
    print(seed,count,epochs,row['development'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--robot',choices=['R2700','R3100','R3330'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--support-seed',type=int,required=True);p.add_argument('--budget',type=int,required=True);p.add_argument('--epochs',type=int,default=300);p.add_argument('--run',required=True)
    a=p.parse_args();run(a.robot,a.seed,a.budget,a.epochs,BASE/'runs'/a.run,a.support_seed)
