import cv2, numpy as np, mediapipe as mp, subprocess, sys
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
src, dst, ss, dur = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
W,H=1080,1920
opt=vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_path='models/selfie_multiclass_256x256.tflite'),output_confidence_masks=True,output_category_mask=False)
seg=vision.ImageSegmenter.create_from_options(opt)
# fixed menorah/table zone (static tripod); coords in 576x1024 preview scale
s=W/576
box=np.zeros((H,W),np.float32)
pts=np.array([[195,575],[400,560],[576,535],[576,1024],[150,1024]],np.float32)*s
cv2.fillPoly(box,[pts.astype(np.int32)],1.0)
box=cv2.GaussianBlur(box,(0,0),30)
def person(rgb):
    out=np.zeros((H,W),np.float32)
    for y0,y1 in [(0,1080),(840,1920),(0,1920)]:
        t=np.ascontiguousarray(rgb[y0:y1])
        r=seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=t))
        p=1-r.confidence_masks[0].numpy_view()
        p=cv2.resize(p,(W,y1-y0),interpolation=cv2.INTER_LINEAR)
        out[y0:y1]=np.maximum(out[y0:y1],p)
    return out
dec=subprocess.Popen(['ffmpeg','-v','error','-ss',ss,'-t',dur,'-i',src,'-vf','hqdn3d=1.5:1.5:3:3','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',dst],stdin=subprocess.PIPE)
ema=None; k=np.ones((9,9),np.uint8); n=0
dbg = len(sys.argv)>5
while True:
    b=dec.stdout.read(W*H*3)
    if len(b)<W*H*3: break
    f=np.frombuffer(b,np.uint8).reshape(H,W,3)
    p=person(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
    ema=p if ema is None else 0.55*p+0.45*ema
    m=np.clip((ema-0.35)/0.3,0,1)
    m=cv2.dilate(m,k)
    m=cv2.GaussianBlur(m,(0,0),6)
    keep=np.maximum(m,box)[...,None]
    ff=f.astype(np.float32)
    # sharpen subject: two-scale unsharp
    g1=cv2.GaussianBlur(ff,(0,0),1.2); g2=cv2.GaussianBlur(ff,(0,0),3.5)
    sharp=ff+0.9*(ff-g1)+0.35*(g1-g2)
    sharp=ff+(sharp-ff)*np.maximum(m,box*0.5)[...,None]   # full deblur on people, milder on menorah
    # background blur (downscale for speed)
    sm=cv2.resize(ff,(W//4,H//4),interpolation=cv2.INTER_AREA)
    sm=cv2.GaussianBlur(sm,(0,0),2.7)
    bg=cv2.resize(sm,(W,H),interpolation=cv2.INTER_LINEAR)
    o=np.clip(sharp*keep+bg*(1-keep),0,255).astype(np.uint8)
    enc.stdin.write(o.tobytes())
    if dbg and n%int(sys.argv[5])==0:
        ov=f.copy(); ov[...,2]=np.clip(ov[...,2]*0.5+keep[...,0]*127,0,255).astype(np.uint8)
        cv2.imwrite(f'dbg_{n:04d}.png',cv2.resize(np.hstack([ov,o]),None,fx=0.4,fy=0.4))
    n+=1
enc.stdin.close(); enc.wait(); print('frames',n)
