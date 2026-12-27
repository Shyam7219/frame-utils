import json,sys,numpy as np,math
def vec(py): p,y=py; return np.array([math.cos(p)*math.sin(y),math.sin(p),math.cos(p)*math.cos(y)])
def ang(a,b): return math.degrees(math.acos(np.clip(vec(a)@vec(b),-1,1)))
R=json.load(open(sys.argv[1])); D=np.degrees
gt=D(np.array([r['gt_f'] for r in R])); gte=D(np.array([r['gt_e'] for r in R])); j1in=D(np.array([r['j1_in'] for r in R]))
print('n',len(R),'judge1 floor',np.mean([ang(np.radians(a),np.radians(b)) for a,b in zip(j1in,gt)]).round(2))
pids=sorted(set(r['pid'] for r in R)); P=np.array([r['pid'] for r in R])
for m in ('lg','ours'):
    o=D(np.array([r[m+'_j1'] for r in R])); o3=D(np.array([r[m+'_j3'] for r in R])); est=D(np.array([r[m+'_est'] for r in R])); oid=D(np.array([r[m+'_j1_id'] for r in R]))
    err=np.array([ang(np.radians(x),[0,0]) for x in o]); err3=np.array([ang(np.radians(x),[0,0]) for x in o3])
    print(f'\n== {m}: eye-contact j1 {err.mean():.2f} (median {np.median(err):.2f})  j3 {err3.mean():.2f}')
    print(' mean output (bias) p/y',o.mean(0).round(2),' sd',o.std(0).round(2), ' |bias|',np.linalg.norm(o.mean(0)).round(2))
    for p in pids: k=P==p; print(f'  {p}: bias {o[k].mean(0).round(2)} sd {o[k].std(0).round(2)}  j3 bias {o3[k].mean(0).round(2)}')
    # under-correction: regress output on input gaze
    for k,nm in ((0,'pitch'),(1,'yaw')):
        s=np.polyfit(gt[:,k],o[:,k],1)[0]; c=np.corrcoef(gt[:,k],o[:,k])[0,1]
        se=np.polyfit(j1in[:,k],o[:,k],1)[0]
        print(f'  {nm}: slope out~gt {s:.3f} (r={c:.2f}); slope out~judge_in {se:.3f}')
    # encoder estimate error and its link to output error
    if m=='ours' or True:
        ee=est-gte; print('  encoder est err (deg, eye-norm) mean',ee.mean(0).round(2),'sd',ee.std(0).round(2),'mean ang',np.mean([ang(np.radians(a),np.radians(b)) for a,b in zip(est,gte)]).round(2))
        for k,nm in ((0,'pitch'),(1,'yaw')):
            c=np.corrcoef(-ee[:,k],o[:,k])[0,1]; s=np.polyfit(-ee[:,k],o[:,k],1)[0]
            print(f'   corr(output_{nm}, -(est-gt)) = {c:.2f}, slope {s:.2f}')
    # identity test: target=own gt, output reading vs input reading
    d=oid-j1in; print('  identity redirect (tgt=gt): judge change mean',d.mean(0).round(2),'sd',d.std(0).round(2))
    print('  pixel change in eye mask',np.mean([r[m+'_dpix'] for r in R]).round(2))
