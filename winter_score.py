"""North Star • an original twelve-bar miniature in E flat for piano and strings."""
import glob
import numpy as np
import soundfile as sf
from scipy import signal
from functools import lru_cache

rate=48000
beat=20/36
length=20*rate
rng=np.random.default_rng(1090)
piano,strings,bells,air=np.zeros((4,length,2))
bank=glob.glob('/Library/Application Support/Logic/EXS Factory Samples/01 Acoustic Pianos/Steinway Piano_consolidated.caf')[0]
samples=np.memmap(bank,dtype='>i2',offset=4096,mode='r').reshape(-1,2)
starts={36:970.85,42:974.942,45:979.011,48:983.104,51:986.198,54:990.29,57:993.367,60:996.45,63:999.555,66:1002.574,69:1006.585,72:1009.598,75:1012.616,78:1015.647,81:1018.654,84:1021.672,87:1024.691,90:1027.715,93:1030.734}
def freq(note):return 440*2**((note-69)/12)
def line(duration):return np.arange(round(rate*duration))/rate
def ramp(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
def filter_audio(x,cut,kind='low',order=2):
    return signal.sosfilt(signal.butter(order,cut,kind,fs=rate,output='sos'),x,axis=0)
def add(part,when,x,gain,pan=0.):
    if x.ndim==1:x=x[:,None]
    y=x*gain*np.sqrt([1-pan,1+pan])
    i=round(when*rate)%length
    a=min(length-i,len(x))
    part[i:i+a]+=y[:a]
    if a<len(x):part[:len(x)-a]+=y[a:]

@lru_cache(None)
def piano_key(note):
    base=min(starts,key=lambda b:abs(b-note))
    start=int((starts[base]-.093)*44100)
    dur=1.92 if base>90 else 2.91 if base>=45 else 3.94
    raw=samples[start:start+int(dur*44100)].astype(float)
    v=abs(raw).mean(1)
    onset=np.where(v>np.percentile(v[:9000],96)*.14)[0][0]
    raw=raw[max(0,onset-150):]
    ratio=rate/44100*freq(base+.083)/freq(note)
    x=signal.resample_poly(raw,round(1000*ratio),1000,axis=0)
    x=filter_audio(x,35,'high')
    x=filter_audio(x,1420+freq(note)*1.72)
    x/=np.std(x[:12500])
    return x

def key(at,n,vol=1,hold=2.35):
    x=piano_key(n)
    u=np.arange(len(x))/rate
    env=ramp(u/.006)*ramp((u[-1]-u)/.29)*np.exp(-np.maximum(0,u-hold*beat)*6.5)
    add(piano,at*beat,x*env[:,None],vol*.103, .23*np.tanh((n-62)/17))

def chime(at,n,vol=1):
    u=line(3.7)
    tone=np.zeros_like(u)
    for ratio,amp,damp in [(1,1,1.48),(1.0017,.43,1.42),(2.008,.21,3.6),(3.016,.088,4.5),(5.23,.035,11)]:
        tone+=amp*np.sin(freq(n)*2*np.pi*ratio*u)*np.exp(-u*damp)
    tone*=ramp(u/.009)*ramp((3.7-u)/.5)
    add(bells,at*beat,tone,vol*.098,rng.uniform(-.4,.4))

def bow(start,stop,n,vol):
    dur=(stop-start)*beat+.77
    u=line(dur)
    attack=.54 if start!=21 else .29
    env=ramp(u/attack)*ramp((dur-u)/.68)
    for i in range(4):
        phase=rng.uniform(-3,3)
        drift=np.sin(2*np.pi*u*rng.uniform(4.3,5.3)+phase)*.000078
        drift+=np.sin(2*np.pi*u*.68+phase)*.00038
        cycles=(u+drift)*freq(n+rng.normal(0,.052))
        s=sum(np.sin(cycles*(k*2*np.pi)+k*phase)*a for k,a in enumerate([0,1,.38,.24,.135,.071,.046,.034,.018]) if k)
        add(strings,start*beat-.27+rng.uniform(-.06,.06),s*env,vol*.016,(i-1.5)*.49)

# Pedal bass and inner voicing. One bar lasts three beats.
harmony=[
 (32,[48,55,58,63]),(34,[50,53,58,65]),(31,[46,53,58,62]),
 (36,[48,55,58,63]),(32,[48,55,58,63]),(41,[48,55,56,63]),
 (34,[46,53,63,65]),(39,[46,53,55,62]),(38,[46,53,58,65]),
 (36,[48,55,58,63]),(32,[48,51,58,63]),(34,[46,53,60,65])]
for bar,(root,notes) in enumerate(harmony):
    b=bar*3
    energy=[.58,.54,.65,.68,.75,.76,.56,1,.82,.75,.48,.42][bar]
    key(b,root,.73*energy,3.3)
    if bar==7:
        for j,n in enumerate(notes):key(b+.032*(j+1),n,.52*energy,3.65)
    else:
        for j,(at,index) in enumerate([(.49,0),(1,1),(1.52,2),(2,3),(2.51,1)]):
            if (bar==6 and at>=1.5) or (bar in [0,1,10,11] and j%2==1):continue
            key(b+at+rng.normal(0,.017),notes[index],energy*[.64,.42,.56,.39,.32][j],2.65-at*.44)
    for n in [root+12,notes[1],notes[2],notes[3]+12]:
        bow(b,b+(2.75 if bar!=6 else 1.5),n,energy*(.65 if bar<2 or bar>=10 else 1.03)*(.52 if n>66 else 1))

# Timestamp in quarter notes, MIDI pitch, dynamic, length.
theme=[
 (0,75,.88,1.5),(.99,77,.7,1.3),(1.99,79,1,2.0),
 (3.52,74,.84,1.65),(4.93,70,.68,1.3),(5.48,72,.52,.82),
 (6.04,74,.92,1.3),(7.01,77,.74,.9),(7.53,79,.64,.85),(8.02,82,.93,1.23),
 (9.02,79,.94,2),(10.48,75,.8,.85),(11.03,74,.69,.74),(11.5,70,.55,.86),
 (12,75,.98,1.13),(13,77,.8,1.29),(14,79,.93,1.55),
 (15.01,80,.88,1.52),(16.03,79,.8,1.1),(16.99,77,.73,1.02),
 (17.52,75,.64,.57),(18,75,.9,1.15),(19.03,74,.71,.85),
 (21,87,1.12,3.8),(21.03,75,.9,3.1),(22.53,82,.75,1.2),(23.51,79,.62,.91),
 (24,77,.81,1.98),(25.51,74,.66,1.3),(26.48,70,.47,.73),
 (27,75,.88,1.82),(28.54,74,.57,.73),(29.00,70,.58,.68),(29.52,67,.5,1.63),
 (30,67,.76,1.38),(31.04,65,.66,1.3),(32.03,63,.69,2.3),
 (33.49,65,.52,1.2),(34.5,70,.47,1.66)]
for at,n,gain,hold in theme:
    key(at,n,gain,hold)
    if at in [0,1.99,6.04,8.02,12,14,15.01,19.03,21,22.53,24,27,30,32.03,34.5]:
        chime(at+.008,n+12 if n<82 else n,gain*.67)
for j,n in enumerate([75,82,87,89,91,94]):
    chime(21+.17*j,n,.66-j*.075)
for start,notes in [(6,[74,77,82,86]),(12,[75,79,82,87]),(23,[79,82,87,94]),(26,[77,82,86,89]),(30,[75,79,82,87])]:
    for j,n in enumerate(notes):
        chime(start+.155*j,n+12 if n<82 else n,.115+j*.016)
for j,n in enumerate([75,79,82,87]):chime(1.66+.10*j,n,.15)

# Air over the lake and a soft wash into the downbeat.
u=line(20)
wind=filter_audio(rng.normal(size=(length,2)),[260,1650],'band',2)
air+=wind*(.006+.003*np.sin(2*np.pi*u*.2))[:,None]
shimmer=filter_audio(rng.normal(size=(length,2)),[1300,6200],'band',2)
air+=shimmer*(.024*np.exp(-abs(u-21*beat)*4.25))[:,None]
for n in (63,70,77,82):
    u=line(1.75)
    add(air,beat*21-1.05,np.sin(u*freq(n)*2*np.pi)*ramp(u/1.)**3*ramp((1.75-u)/.75),.013)

# Stereo room with wrapped tails so the harmony carries through the cut.
def room(source,seconds):
    tt=line(seconds)
    wet=np.zeros_like(source)
    for ch in range(2):
        impulse=rng.standard_normal(len(tt))*np.exp(-tt*6.35/seconds)*ramp((tt-.022)/.08)
        impulse=filter_audio(impulse,[145,5800],'band')
        impulse/=np.linalg.norm(impulse)
        for delay,amt in [(33,.25),(57,.20),(108,.15)]:
            impulse[round(rate*(delay+ch*5)/1000)]+=amt
        v=signal.fftconvolve(source[:,ch]*.66+source[:,1-ch]*.34,impulse)
        wet[:,ch]=v[:length]
        wet[:len(v)-length,ch]+=v[length:]
    return wet
# A small echo in the ice. Three pairs of harmonics gradually spread out.
for k,n in enumerate([87,82,79,77,75]):
    chime(1.77+.165*k+.026*k*k,n,.29-.025*k)

# A quiet countermelody rising behind the aurora.
for t0,t1,n,v in [(20.99,23.82,67,.86),(23.77,25.2,70,.66),
                  (25.2,26.95,74,.63),(26.95,28.3,75,.62),
                  (28.3,29.9,67,.52),(29.9,31.25,63,.34)]:
    bow(t0,t1,n,v)

# Light rolls out from the crown into the snow.
for j,n in enumerate([94,91,89,87,82,79,77,75]):
    chime(22.08+.112*j,n,.19-.009*j)
for j,n in enumerate([63,67,70,74,77,82]):
    key(20.982+.056*j,n,.165,3.4)
key(21.011,27,.28,3.4)
clock=line(20)/beat
crest=ramp((clock-20.83)/.31)*ramp((30-clock)/3.8)
duck=ramp((clock-10.1)/4)*ramp((21-clock)/.52)
curve=1-.18*duck+.095*crest
curve-=.13*ramp((clock-18.1)/2.4)*ramp((21-clock)/.23)
mix=piano+strings+bells+air+room(piano*.345+strings*.56+bells*.86+air*.61,5.45)
mix*=curve[:,None]
mix=np.tanh(mix*1.05)
mix*=.835/abs(mix).max()
sf.write('work/north-star.wav',mix,rate,subtype='PCM_24')
