"""Create a private, synchronized visual reference strip with the new score."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
def compare(labels,inputs,name):
    n=len(labels)
    h,w=960,576*n
    image=Image.new('RGB',(w,h),(9,14,23))
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',17,index=1)
    for i,text in enumerate(labels):
        color='#89E7D3' if text=='NORTH STAR' else '#B2BCCB'
        draw.text((i*576+288,35),text,anchor='mm',font=font,fill=color)
    bg='work/labels'+str(n)+'.png'
    image.save(bg)
    cmd=['ffmpeg','-loglevel','error','-y']
    for path in inputs:cmd+=['-i',path]
    cmd+=['-loop','1','-framerate','30','-i',bg]
    graph=f'[{n}:v]format=yuv420p[b0];'
    for i in range(n):
        graph+=f'[{i}:v]scale=486:864:flags=lanczos:out_color_matrix=bt709,setsar=1,format=yuv420p[c{i}];[b{i}][c{i}]overlay={i*576+44}:70:shortest=1[b{i+1}];'
    cmd+=['-filter_complex',graph[:-1],'-map',f'[b{n}]','-map','1:a','-c:a','copy','-c:v','libx264','-crf','16','-preset','fast','-threads','6','-t','20','-movflags','+faststart','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','work/review/'+name+'.mp4']
    subprocess.run(cmd,check=True)

Path('work/review').mkdir(exist_ok=True)
final='out/North Star V2.mp4'
with ThreadPoolExecutor(2) as pool:
    a=pool.submit(compare,['TREE  /  @dwcminh.ascii','NORTH STAR','AURORA  /  @dwcminh.ascii'],['references/DfoWsojSWA2.mp4',final,'references/Df5AMo0yPrt.mp4'],'References')
    b=pool.submit(compare,['FIRST CUT','NORTH STAR'],['work/first-cut/North Star.mp4',final],'Before and After')
    a.result()
    b.result()
