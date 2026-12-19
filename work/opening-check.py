import cv2 as cv
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
paths=['work/pre-brightness/North Star.mp4','out/North Star V2.mp4']
labels=['PREVIOUS','BRIGHTER OPENING']
canvas=Image.new('RGB',(912,620),(8,14,26))
draw=ImageDraw.Draw(canvas)
face=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',16,index=1)
for n,source in enumerate(paths):
    cap=cv.VideoCapture(source)
    luma=[]
    diff=[]
    while True:
        ok,bgr=cap.read()
        if not ok:break
        scaled=cv.resize(bgr[:1344],(440,548),interpolation=cv.INTER_AREA)
        if not luma:
            first=scaled.copy()
            canvas.paste(Image.fromarray(first[:,:,::-1]),(12+n*448,57))
            draw.text((232+n*448,29),labels[n],font=face,fill=('#B4C0D2','#8DEADB')[n],anchor='mm')
        else:
            diff.append(cv.absdiff(scaled,prev).mean())
        luma.append(scaled.mean((0,1)) @ [.0722,.7152,.2126])
        prev=scaled
    cap.release()
    print(source,len(luma),np.mean(luma[:60]),np.mean(luma[400:480]),cv.absdiff(first,prev).mean(),np.max(diff))
    assert len(luma)==600
canvas.save('work/review/Opening.jpg',quality=98,subsampling=0)
