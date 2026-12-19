import numpy as np,cv2 as cv
from pathlib import Path
for path in ['work/first-cut/North Star.mp4','out/North Star V2.mp4']:
    player=cv.VideoCapture(path)
    seq=[]
    while True:
        ok,img=player.read()
        if not ok:break
        seq.append(cv.resize(img[:1344],(270,336),interpolation=cv.INTER_AREA))
    assert len(seq)==600
    seq=np.asarray(seq)
    motion=cv.absdiff(seq.reshape(-1,270,3),np.roll(seq,1,axis=0).reshape(-1,270,3)).reshape(seq.shape)
    d=motion.mean((1,2,3))
    print(path,'mean absolute channel change from 13.33 through 16.66 seconds',round(d[400:500].mean(),2),'range',round(d.min(),2),round(d.max(),2),'seam',round(d[0],2),'average near seam',round(np.r_[d[590:],d[:10]].mean(),2))
    print('peak near',d.argsort()[-10:])
    print('star height',[(j,np.argwhere(seq[j,:75,:,2]>245)[:,0].mean()) for j in (400,430,460)])
