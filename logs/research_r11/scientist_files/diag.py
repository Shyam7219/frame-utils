import sys, os, json, numpy as np, cv2, h5py
R="/Users/prathameshphadtare/Projects/job-search-toolkit/eyelock"
model=sys.argv[1]; sys.argv=[sys.argv[0], model]
sys.path.insert(0, R+"/bench"); os.chdir(R)
import ours_bench as OB; GB=OB.GB
sup=h5py.File(os.path.join(GB.BD,"MPIIFaceGaze_supplementary.h5"),"r"); rows=[]
PIDS=sys.argv_pids if hasattr(sys,'argv_pids') else os.environ.get("PIDS","p13,p14").split(",")
PER=int(os.environ.get("PER","60"))
for pid in PIDS:
    g=sup[pid]; n=g["file_name"].shape[0]
    for i in np.linspace(0,n-1,PER).astype(int):
        img=cv2.imread(os.path.join(GB.BD,"MPIIFaceGaze",g["file_name"][i].decode()))
        fx,fy,cx,cy=g["camera_parameters"][i]; K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        rgb=cv2.undistort(img,K,g["distortion_parameters"][i])[:,:,::-1].copy()
        rvec,tvec=g["head_pose"][i,:3].reshape(3,1),g["head_pose"][i,3:].reshape(3,1)
        Wf,Rf,lm,go_f=GB.normaliser(rvec,tvec,K,"face",500,(128,128)); We,Re,_,go_e=GB.normaliser(rvec,tvec,K,"eyes",1300,(256,64))
        gcf=g["3d_gaze_target"][i]-go_f; gcf/=np.linalg.norm(gcf); gt_f=GB.cam_gaze_to_norm(gcf,Rf)
        gce=g["3d_gaze_target"][i]-go_e; gce/=np.linalg.norm(gce); gt_e=GB.cam_gaze_to_norm(gce,Re)
        eyes=cv2.warpPerspective(rgb,We,(256,64)); me=GB.eye_mask(We,lm,K,rvec,tvec,(256,64))
        j1_in=GB.judge1_gaze(rgb,Wf); j3_in=OB.judge3_gaze(rgb,rvec,tvec,K)
        tgt_e=GB.cam_gaze_to_norm(GB.norm_to_cam_gaze(np.zeros(2),Rf),Re)
        row=dict(pid=pid,i=int(i),gt_f=gt_f.tolist(),gt_e=gt_e.tolist(),tgt_e=tgt_e.tolist(),j1_in=np.asarray(j1_in).tolist(),j3_in=j3_in.tolist())
        for name,fn in (("lg",GB.lg_redirect),("ours",OB.ours_redirect)):
            eo,est=fn(eyes,tgt_e); out=GB.paste_back(rgb,eo,We,me)
            row[name+"_est"]=np.asarray(est,float).tolist(); row[name+"_j1"]=GB.judge1_gaze(out,Wf).tolist(); row[name+"_j3"]=OB.judge3_gaze(out,rvec,tvec,K).tolist()
            # also: identity (target = own gt) to see how much the pipeline itself moves judge reading
            eo2,_=fn(eyes,gt_e.astype(np.float32)); out2=GB.paste_back(rgb,eo2,We,me); row[name+"_j1_id"]=GB.judge1_gaze(out2,Wf).tolist()
            # iris move magnitude: mean abs pixel change inside mask
            row[name+"_dpix"]=float((np.abs(eo.astype(float)-eyes.astype(float)).mean(2)*me).sum()/me.sum())
        rows.append(row)
out=os.environ.get("OUT","/private/tmp/claude-501/s/872416633711/scratchpad/rows.json"); json.dump(rows,open(out,"w")); print("saved",len(rows),out)
