from PIL import Image,ImageDraw,ImageFont
import cv2 as cv
import numpy as np
c=Image.new('RGB',(928,860),(8,14,26))
d=ImageDraw.Draw(c)
font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',16,index=1)
for i,src in enumerate(['work/pre-ascii/North Star.mp4','out/North Star V2.mp4']):
    cap=cv.VideoCapture(src)
    x=12+458*i
    d.text((x+223,29),['PREVIOUS','REVISED'][i],anchor='mm',font=font,fill=['#C2CAD4','#96EDDB'][i])
    last=None
    luma=[]
    for f in range(600):
        ok,frame=cap.read()
        assert ok
        small=cv.resize(frame[:1344],(270,336),interpolation=cv.INTER_AREA)
        luma.append(np.mean(small @ np.array([.0722,.7152,.2126],dtype='f')))
        if f==0:
            start=small
            c.paste(Image.fromarray(cv.resize(frame[:617],(446,255),interpolation=cv.INTER_AREA)[:,:,::-1]),(x,55))
        if f==448:
            c.paste(Image.fromarray(cv.resize(frame[:1272],(446,526),interpolation=cv.INTER_AREA)[:,:,::-1]),(x,322))
        last=small
    print(src,'mean Y opening',np.mean(luma[:60]),'reveal',np.mean(luma[400:480]),'seam',cv.absdiff(start,last).mean())
    cap.release()
c.save('work/review/ASCII.jpg',quality=98,subsampling=0)
