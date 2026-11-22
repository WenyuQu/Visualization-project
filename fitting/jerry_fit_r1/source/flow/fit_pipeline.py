"""中文说明：真实轨迹提取、稳态拟合和按文件留出的验证；不拼接全局时间。"""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'

def log(message):print(message,flush=True)
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def extract(tracks,settings):
    """每条轨迹用不重叠十毫秒窗估速度，再聚合成每轨迹每血管段一个观测。"""
    with np.load(DATA/'geometry.npz') as f:xyz=f['xyz_mm'].astype(float);radius=f['radius_mm'].astype(float);offsets=f['offsets']
    branch=np.repeat(np.arange(len(offsets)-1),np.diff(offsets));tree=cKDTree(xyz)
    ref=np.array([np.median(radius[a:b]) for a,b in zip(offsets[:-1],offsets[1:])])
    rows=[];inventory=[];total_windows=0;accepted=0
    paths=sorted(Path(tracks).glob('tracks_*.mat'))
    if [p.name for p in paths]!=[f'tracks_{i:03d}.mat' for i in range(1,16)]:
        raise ValueError('此预设要求 tracks_001.mat 至 tracks_015.mat，不能用排序位置替代缺失文件')
    for file_id,path in enumerate(paths,start=1):
        if file_id>15:raise ValueError('当前预设验证仅用于这十五个文件，请先明确新数据划分')
        cells=loadmat(path,variable_names=['tracks'])['tracks'].ravel(order='F')
        mids=[];vel=[];tids=[];times=[]
        for tid,raw in enumerate(cells):
            if raw.ndim!=2 or raw.shape[1]!=4 or len(raw)<3 or not np.isfinite(raw).all():continue
            t=raw[:,3].astype(float)/1000;x=raw[:,[1,2,0]].astype(float)
            dt=np.diff(t);ds=np.linalg.norm(np.diff(x,axis=0),axis=1)
            # 先按异常时间/空间跳变切开，绝不跨缺口求速度，也不重排时间。
            cuts=np.r_[0,np.flatnonzero((dt<=0)|(dt>.01)|(ds>.15))+1,len(t)]
            for lo,hi in zip(cuts[:-1],cuts[1:]):
                if hi-lo<3 or t[hi-1]-t[lo]<settings['window_seconds']:continue
                bounds=np.arange(t[lo],t[hi-1]+1e-10,settings['window_seconds'])
                idx=np.unique(np.searchsorted(t[lo:hi],bounds)+lo)
                idx=idx[idx<hi]
                if len(idx)<2:continue
                left,right=idx[:-1],idx[1:];span=t[right]-t[left]
                good=span>=settings['window_seconds']*.8
                left,right,span=left[good],right[good],span[good]
                if not len(left):continue
                mids.append((x[left]+x[right])/2);vel.append((x[right]-x[left])/span[:,None])
                tids.append(np.full(len(left),tid+1));times.append((t[left]+t[right])/2)
        mid=np.concatenate(mids);velocity=np.concatenate(vel);trackid=np.concatenate(tids);localtime=np.concatenate(times)
        total_windows+=len(mid);file_parts=[]
        # 分块 KD 查询，避免所有文件的原始点和邻居表同时占用内存。
        for begin in range(0,len(mid),80000):
            stop=min(begin+80000,len(mid));p=mid[begin:stop];v=velocity[begin:stop]
            distances,neighbors=tree.query(p,k=8,workers=4);nearest=neighbors[:,0];eid=branch[nearest]
            lo=offsets[eid];hi=offsets[eid+1]-1
            starts=np.stack([np.maximum(nearest-1,lo),np.minimum(nearest,hi-1)],axis=1)
            a=xyz[starts];delta=xyz[starts+1]-a;length2=np.sum(delta**2,axis=2)
            alpha=np.clip(np.sum((p[:,None,:]-a)*delta,axis=2)/np.maximum(length2,1e-24),0,1)
            projection=a+alpha[:,:,None]*delta;d=np.linalg.norm(p[:,None,:]-projection,axis=2)
            chosen=np.argmin(d,axis=1);rr=np.arange(len(p));start=starts[rr,chosen];fraction=alpha[rr,chosen]
            direction=delta[rr,chosen]/np.sqrt(np.maximum(length2[rr,chosen],1e-24))[:,None]
            R=radius[start]+fraction*(radius[start+1]-radius[start]);rho=d[rr,chosen]/R
            axial=np.sum(v*direction,axis=1);speed=np.linalg.norm(v,axis=1)
            other=np.min(np.where(branch[neighbors]!=eid[:,None],distances,np.inf),axis=1)
            # 排除近分叉端点和相邻血管归属不清的点；匹配不使用基线预测方向。
            along=(start-lo+fraction)/np.maximum(hi-lo,1)
            valid=(rho<settings['max_rho'])&(np.abs(axial)>.7*speed)&(speed>0)&(along>.1)&(along<.9)&(other>d[rr,chosen]+.01)
            # 归一到该段参考半径：同一 Q 下消除沿程半径变化对比较的影响。
            y=axial*(R/ref[eid])**2
            ids=np.flatnonzero(valid);accepted+=len(ids)
            file_parts.append(np.column_stack([trackid[begin:stop][ids],eid[ids],rho[ids],y[ids],R[ids],axial[ids],localtime[begin:stop][ids]]))
        values=np.concatenate(file_parts)
        if len(values):
            order=np.lexsort((values[:,1],values[:,0]));values=values[order]
            split=np.r_[0,np.flatnonzero(np.any(np.diff(values[:,:2],axis=0)!=0,axis=1))+1,len(values)]
            for lo,hi in zip(split[:-1],split[1:]):
                z=values[lo:hi];med=np.median(z,axis=0)
                # 单轨迹内多个插值窗口只形成一个独立权重，避免伪造样本量。
                rows.append([file_id,int(med[0]),int(med[1]),med[2],med[3],med[4],med[5],len(z)])
        inventory.append(dict(file=path.name,sha256=digest(path),tracks=len(cells),windows=len(mid),accepted_windows=len(values)))
        log(f'已处理 {file_id}/15：{path.name}，有效窗口 {len(values):,}')
    if len(inventory)!=15:raise ValueError('此预设要求完整十五个 MAT 文件')
    np.savez_compressed(DATA/'observations.npz',rows=np.asarray(rows),reference_radius_mm=ref,columns=np.array(['file_id','track_id','vessel_id','rho','reference_axial_speed_mm_s','local_radius_mm','local_axial_speed_mm_s','window_count']))
    manifest=dict(inputs=inventory,geometry_sha256=digest(DATA/'geometry.npz'),settings=settings,total_windows=total_windows,accepted_windows=accepted,track_vessel_observations=len(rows),clock='仅使用轨迹内部时间差；跨文件时间轴未拼接')
    (DATA/'extraction_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))

def metrics(y,pred,weights):
    error=pred-y;w=weights/weights.sum()
    return dict(mae_mm_s=float(np.sum(w*np.abs(error))),rmse_mm_s=float(np.sqrt(np.sum(w*error**2))),bias_mm_s=float(np.sum(w*error)),direction_agreement=float(np.sum(w*(np.sign(y)==np.sign(pred)))))
def fit(settings):
    """所有拟合参数仅来自前十个文件；后五个文件仅参与误差计算。"""
    with np.load(DATA/'observations.npz') as f:obs=f['rows'];ref=f['reference_radius_mm']
    with np.load(DATA/'baseline_network.npz') as f:q=f['flow_mm3_s']
    n=len(ref);baseline=2*q/(np.pi*ref**2)
    fitted=np.full(n,np.nan);centers=np.full((n,5),np.nan);values=np.full((n,5),np.nan)
    train=np.isin(obs[:,0],settings['training_files']);test=np.isin(obs[:,0],settings['test_files'])
    assert not np.any(train&test)
    # 按分支排序后线性分组，避免逐分支扫描全体样本。
    order=np.argsort(obs[:,2]);obs=obs[order];train=train[order];test=test[order]
    edges=obs[:,2].astype(int);cuts=np.r_[0,np.flatnonzero(np.diff(edges))+1,len(obs)]
    predictions=np.full((len(obs),3),np.nan);predictions[:,0]=baseline[edges]*(1-obs[:,3]**2)
    branches=[];radial_bins=np.linspace(0,settings['max_rho'],6)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        e=edges[lo];z=obs[lo:hi];tr=z[train[lo:hi]];te=z[test[lo:hi]]
        if len(tr)>=settings['min_train_tracks']:
            # 一参数稳健抛物线拟合：中位数斜率允许数据决定真实运动方向。
            fitted[e]=np.median(tr[:,4]/(1-tr[:,3]**2))
            predictions[lo:hi,1]=fitted[e]*(1-z[:,3]**2)
            for b in range(5):
                subset=tr[(tr[:,3]>=radial_bins[b])&(tr[:,3]<radial_bins[b+1])]
                if len(subset)>=3:centers[e,b]=np.median(subset[:,3]);values[e,b]=np.median(subset[:,4])
            good=np.isfinite(centers[e])
            if good.sum()>=3:
                # 经验剖面只在有支持的径向范围内插值，不把外推冒充数据。
                inside=(z[:,3]>=centers[e,good].min())&(z[:,3]<=centers[e,good].max())
                predictions[lo:hi,2]=np.where(inside,np.interp(z[:,3],centers[e,good],values[e,good]),np.nan)
        row=dict(vessel_id=int(e),train_tracks=len(tr),test_tracks=len(te),radius_um=float(ref[e]*1000),baseline_peak_mm_s=float(baseline[e]),fitted_peak_mm_s=float(fitted[e]) if np.isfinite(fitted[e]) else None,baseline_flow_mm3_s=float(q[e]),fitted_flow_mm3_s=float(fitted[e]*np.pi*ref[e]**2/2) if np.isfinite(fitted[e]) else None)
        localtest=test[lo:hi]
        for k,name in enumerate(['baseline','fit','empirical']):
            mask=localtest&np.isfinite(predictions[lo:hi,k]);count=int(mask.sum());row[name+'_test_n']=count
            row[name+'_mae']=float(np.mean(np.abs(predictions[lo:hi,k][mask]-z[mask,4]))) if count>=settings['min_test_tracks'] else None
        # 两条曲线的优劣用同一批留出样本比较。
        common=localtest&np.isfinite(predictions[lo:hi]).all(axis=1);row['common_test_n']=int(common.sum())
        if common.sum()>=settings['min_test_tracks']:
            for k,name in enumerate(['baseline','fit','empirical']):row[name+'_common_mae']=float(np.mean(np.abs(predictions[lo:hi,k][common]-z[common,4])))
        branches.append(row)
    branch_valid=np.zeros(n,bool)
    for row in branches:branch_valid[row['vessel_id']]=row['common_test_n']>=settings['min_test_tracks']
    common=test&np.isfinite(predictions).all(axis=1)&branch_valid[edges]
    # 全局误差对独立轨迹等权：同一轨迹跨越多段时总权重仍为一。
    def weights(mask):
        key=obs[mask,0].astype(np.int64)*10000000+obs[mask,1].astype(np.int64)
        _,inverse,count=np.unique(key,return_inverse=True,return_counts=True)
        return 1/count[inverse]
    scores={name:metrics(obs[common,4],predictions[common,k],weights(common)) for k,name in enumerate(['baseline','fit','empirical'])}
    # 更广覆盖的抛物线拟合单独报告，避免与三方法公共样本集混淆。
    valid_fit=np.zeros(n,bool)
    for row in branches:valid_fit[row['vessel_id']]=row['fit_test_n']>=settings['min_test_tracks']
    broader=test&np.isfinite(predictions[:,1])&valid_fit[edges]
    broad={name:metrics(obs[broader,4],predictions[broader,k],weights(broader)) for k,name in enumerate(['baseline','fit'])}
    summary=dict(total_vessels=n,observed_vessels=len(branches),train_observations=int(train.sum()),test_observations=int(test.sum()),common_test_observations=int(common.sum()),common_vessels=int(branch_valid.sum()),common_unique_tracks=int(len(np.unique(obs[common,0].astype(np.int64)*10000000+obs[common,1].astype(np.int64)))),scores=scores,broad_scores=broad,broad_test_observations=int(broader.sum()),broad_vessels=int(valid_fit.sum()),training_files=settings['training_files'],heldout_files=settings['test_files'],temporal_flow_enabled=False,validation_scope='固定重建几何下的留文件速度验证；几何来自全数据，并非端到端独立解剖验证。评估目标是轨迹估计的速度，不是已知真实血流。',target='参考半径处有符号轴向速度 mm/s；不同方法使用相同留出样本，整体按轨迹等权。',fit_limitations='拟合与经验插值尚未加入全网络流量守恒约束；不能直接替换当前守恒动画的边流量。半径与轨迹匹配仍有误差。')
    (DATA/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (DATA/'branches.json').write_text(json.dumps(branches,ensure_ascii=False,indent=2))
    np.savez_compressed(DATA/'comparison.npz',observations=obs,predictions=predictions,train=train,test=test,common=common,baseline_peak=baseline,fitted_peak=fitted,radial_centers=centers,radial_values=values,reference_radius_mm=ref)
    np.savez_compressed(DATA/'fit_input.npz', fitted_peak=fitted, reference_radius_mm=ref)
    import csv
    columns=['vessel_id','radius_um','train_tracks','test_tracks','baseline_peak_mm_s','fitted_peak_mm_s','baseline_flow_mm3_s','fitted_flow_mm3_s','baseline_mae','fit_mae','empirical_mae','baseline_test_n','fit_test_n','empirical_test_n','common_test_n','baseline_common_mae','fit_common_mae','empirical_common_mae']
    with (DATA/'vessel_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(branches)
    log(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tracks',type=Path);parser.add_argument('--reuse',action='store_true');args=parser.parse_args()
    settings=json.loads((ROOT/'settings.json').read_text())
    if not args.reuse:extract(args.tracks or settings['tracks_directory'],settings)
    fit(settings)
