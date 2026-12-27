import sys, os, numpy as np, cv2, h5py, torch, math
R="/Users/prathameshphadtare/Projects/job-search-toolkit/eyelock"; os.chdir(R)
sys.path.insert(0,R+"/train"); sys.path.insert(0,R+"/bench")
import export_onnx as EX
import gaze_bench as GB
sup=h5py.File(os.path.join(GB.BD,"MPIIFaceGaze_supplementary.h5"),"r")
def prep(x):
    y=cv2.cvtColor(x,cv2.COLOR_RGB2YCrCb); y[:,:,0]=cv2.equalizeHist(y[:,:,0]); return (cv2.cvtColor(y,cv2.COLOR_YCrCb2RGB).astype(np.float32)/127.5-1).transpose(2,0,1)
def data(pid,N=80):
    g=sup[pid]; n=g["file_name"].shape[0]; X=[];Y=[]
    for i in np.linspace(0,n-1,N).astype(int):
        img=cv2.imread(os.path.join(GB.BD,"MPIIFaceGaze",g["file_name"][i].decode()))
        fx,fy,cx,cy=g["camera_parameters"][i]; K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        rgb=cv2.undistort(img,K,g["distortion_parameters"][i])[:,:,::-1].copy()
        rvec,tvec=g["head_pose"][i,:3].reshape(3,1),g["head_pose"][i,3:].reshape(3,1)
        We,Re,lm,go=GB.normaliser(rvec,tvec,K,"eyes",1300,(256,64)); Rh,_=cv2.Rodrigues(rvec)
        ge=g["3d_gaze_target"][i]-go; ge/=np.linalg.norm(ge); hm=Re@Rh
        X.append(prep(cv2.warpPerspective(rgb,We,(256,64)))); Y.append(np.r_[GB.cam_gaze_to_norm(ge,Re),[math.asin(hm[1,2]),math.atan2(hm[0,2],hm[2,2])]])
    return torch.from_numpy(np.stack(X)),np.degrees(np.array(Y))
D={p:data(p) for p in ("p00","p05","p13","p14")}
for ck in sys.argv[1:]:
    m=EX.Redirector(ck).eval(); print("==",os.path.basename(ck), "fc_pl2 |W|",m.enc.encoder_fc_pseudo_labels2.weight.norm().item())
    for p,(X,Y) in D.items():
        with torch.no_grad(): pls,_=m.enc(X)
        g=np.degrees(pls[-1].numpy()); h=np.degrees(pls[-2].numpy())
        r=lambda a,b: np.corrcoef(a,b)[0,1]
        print(f" {p} ({'VAL' if p in ('p13','p14') else 'train'}): gaze est sd {g.std(0).round(2)} vs gt sd {Y[:,:2].std(0).round(1)}; r pitch {r(g[:,0],Y[:,0]):.2f} yaw {r(g[:,1],Y[:,1]):.2f} | head est sd {h.std(0).round(2)} r {r(h[:,0],Y[:,2]):.2f},{r(h[:,1],Y[:,3]):.2f}")
