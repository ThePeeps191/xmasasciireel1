"""Render the reel frame by frame and mux its stereo score."""
from pathlib import Path
import subprocess, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from north_star import render, editor_pages
from collections import deque

def main():
    start=time.monotonic()
    Path('out').mkdir(exist_ok=True)
    editor_pages()
    cmd=['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1080x1920','-framerate','30','-i','-','-i','work/north-star.wav',
         '-vf','scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
         '-c:v','libx264','-preset','medium','-crf','15','-threads','6','-g','60','-bf','3',
         '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','out/North Star V2.mp4']
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc, ThreadPoolExecutor(5) as pool:
        seq=iter(range(600))
        q=deque(pool.submit(render,next(seq)) for _ in range(8))
        for i in range(600):
            frame=q.popleft().result()
            if i<592:q.append(pool.submit(render,next(seq)))
            enc.stdin.write(frame.tobytes())
            if i==448:
                Image.fromarray(frame).save('out/North Star V2 - Cover.jpg',quality=98,subsampling=0)
            if i%30==0: print(i,round(time.monotonic()-start,1),flush=True)
        enc.stdin.close()
        if enc.wait():raise RuntimeError('ffmpeg failed')
if __name__=='__main__':main()
