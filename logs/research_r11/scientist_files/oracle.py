import sys, os, json, numpy as np, cv2, h5py, math
R="/Users/prathameshphadtare/Projects/job-search-toolkit/eyelock"; sys.argv=[sys.argv[0], R+"/models_ours/twoeye.onnx"]
sys.path.insert(0, R+"/bench"); os.chdir(R)
import ours_bench as OB; GB=OB.GB
sup=h5py.File(os.path.join(GB.BD,"MPIIFaceGaze_supplementary.h5"),"r"); C=[0,0.3,0.5,0.8]; res={c:[] for c in C}
for pid in ("p13","p14"):
    g=sup[pid]; n=g["file_name"].shape[0]
    for i in np.linspace(0,n-1,60).astype(int):
        img=cv2.imread(os.path.join(GB.BD,"MPIIFaceGaze",g["file_name"][i].decode()))
        fx,fy,cx,cy=g["camera_parameters"][i]; K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        rgb=cv2.undistort(img,K,g["distortion_parameters"][i])[:,:,::-1].copy()
        rvec,tvec=g["head_pose"][i,:3].reshape(3,1),g["head_pose"][i,3:].reshape(3,1)
        Wf,Rf,lm,go_f=GB.normaliser(rvec,tvec,K,"face",500,(128,128)); We,Re,_,go_e=GB.normaliser(rvec,tvec,K,"eyes",1300,(256,64))
        gce=g["3d_gaze_target"][i]-go_e; gce/=np.linalg.norm(gce); gt_e=GB.cam_gaze_to_norm(gce,Re)
        eyes=cv2.warpPerspective(rgb,We,(256,64)); me=GB.eye_mask(We,lm,K,rvec,tvec,(256,64))
        tgt_e=GB.cam_gaze_to_norm(GB.norm_to_cam_gaze(np.zeros(2),Rf),Re)
        for c in C:
            t=(tgt_e - c*gt_e).astype(np.float32); eo,_=OB.ours_redirect(eyes,t); out=GB.paste_back(rgb,eo,We,me)
            res[c].append(np.degrees(GB.judge1_gaze(out,Wf)).tolist())
for c in C:
    o=np.array(res[c]); e=np.mean([GB.ang_err(np.radians(x),[0,0]) for x in o])
    print(f"target = camera - {c}*true_input_gaze: eye-contact j1 {e:.2f}  mean out {o.mean(0).round(2)}  sd {o.std(0).round(2)}")
