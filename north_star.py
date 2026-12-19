"""North Star • 600 frames on a winter lake."""
from pathlib import Path
import os, sys, math, functools
import numpy as np
from numpy import sin, cos, exp, pi, sqrt, abs, maximum, minimum
from PIL import Image, ImageFont, ImageDraw
import cv2 as cv
cv.setNumThreads(1)

W, H, VIEW = 1080, 1920, 1344
CW, CH = 8, 12
COLS, ROWS = W // CW, VIEW // CH
CX, TIP, SHORE = 516., 198., 744.
TAU = 2*pi
FONT = '/System/Library/Fonts/Menlo.ttc'
Y, X = np.mgrid[:ROWS,:COLS].astype('f')
X = X*CW+CW/2
Y = Y*CH+CH/2
R = np.random.default_rng(20261224)
rnd = R.random
grain = rnd(X.shape).astype('f')

def clip(x):
    return np.clip(x, 0., 1.)

def smooth(x):
    x = clip(x)
    return x*x*(3 - 2*x)

def ramp(a, b, t):
    return smooth((t-a)/(b-a))

def tint(light, color):
    return np.asarray(light,dtype='f')[...,None] * np.asarray(color,dtype='f')

def mix(a, b, k):
    weight = np.asarray(k, dtype='f')[...,None]
    return a*(1-weight) + b*weight

def blur(img,sigma):
    return cv.GaussianBlur(img,(0,0),sigma)

def noise(nx,ny):
    return cv.resize(R.standard_normal((ny,nx)).astype('f'), (COLS,ROWS), interpolation=cv.INTER_CUBIC)

def remap(img, x, y):
    return cv.remap(img,(x/CW-.5).astype('f'),(y/CH-.5).astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)

def letters(chars, value):
    return np.frombuffer(chars.encode(),np.uint8)[(clip(value)*(len(chars)-.001)).astype(int)]

def atlas(width,height,size):
    masks=[]
    font=ImageFont.truetype(FONT,size,index=1)
    for c in range(128):
        im=Image.new('L',(width,height))
        if c>=32:
            pen=ImageDraw.Draw(im)
            pen.text((width/2,height/2-.5),chr(c),font=font,anchor='mm',fill=255)
        masks.append(np.asarray(im))
    return np.asarray(masks,dtype='f')/255

# Render a slightly wider type cell while keeping the 3D simulation intact.
TYPE_W, TYPE_H = 9, 14
GLYPH=atlas(TYPE_W, TYPE_H, 15)

def typeset(chars, color, field):
    grid=(W//TYPE_W, VIEW//TYPE_H)
    chars=cv.resize(chars,grid,interpolation=cv.INTER_NEAREST_EXACT)
    color=cv.resize(color,grid,interpolation=cv.INTER_AREA)
    ink=GLYPH[chars].transpose(0,2,1,3).reshape(VIEW,W)
    paper=cv.resize(field,(W,VIEW),interpolation=cv.INTER_LINEAR)
    focus=clip(color.max(axis=2)/135)
    paper *= cv.resize(1-.09*focus,(W,VIEW))[...,None]
    return paper + ink[...,None]*cv.resize(color*1.13,(W,VIEW),interpolation=cv.INTER_NEAREST)

# The skyline is a sequence of uneven ridges. Shadow follows the slope.
def alpine():
    base = tint(1+0*X,[3,8,24]) + tint((Y/740)**1.7,[19,48,84])
    base += tint(exp(-((Y-595)/98)**2),[32,52,74])
    base += tint(noise(8,8)*.65+noise(28,29)*.38,[1,2,3])
    ink = tint(grain**8,[15,32,54])
    chars = letters('    . . :. ', grain)
    rim = np.full(COLS,700)
    for j,(xs,ys) in enumerate([
        ([0,85,130,226,294,420,520,670,791,900,962,1020,1080],
         [465,389,440,490,458,560,552,533,419,499,465,401,428]),
        ([0,74,175,228,326,442,529,635,693,810,876,942,1080],
         [509,528,449,503,555,590,607,551,573,520,468,514,480]),
        ([0,136,271,392,538,642,769,925,1080],
         [549,590,576,631,655,610,600,553,519])]):
        top = np.interp(X[0],xs,ys)+noise(48,2)[0]*7+noise(121,3)[0]*4
        rim = minimum(rim,top)
        d = Y-top
        slope = np.interp((X+maximum(d,0)*.53+noise(14,11)*3.5).ravel(),X[0],top).reshape(X.shape)
        side = np.gradient(top)/CW
        ridges = noise(45,7)*.28+noise(118,23)*.12
        light = clip(.33+np.gradient(slope,axis=1)*.041+ridges*.56-d/145)
        frost = light**1.39 * (1-j*.39)
        m = d>0
        haze = clip(d/130)
        base[m] = (tint(1+X*0,[19-j*7,45-j*14,78-j*20])+tint(frost,[59,86,109])+tint(haze,[8,18,26]))[m]
        ink[m] = (tint(.13+frost,[71,106,135])*(.44+grain[...,None]*.6))[m]
        chars[m] = np.where(side<0,letters(' .:!/7A#',light+.07),letters(' .:i|V%#',light+.07))[m]
    for j in range(3):
        line = 640+j*28+33*sin(X[0]/220-.63+j*.65)-38*(abs(X[0]-540)/540)**2 + noise(17,2)[0]*7
        roots = 708+j*11
        heights=R.uniform(12,43+16*j,COLS)
        for i in range(COLS):
            x=X[0,i]
            if rnd()>.64:continue
            d=Y-line[i]+heights[i]
            tree=(d>=0)&(abs(X-x)<2+d*.205)&(Y<=line[i]+9)
            base[tree]=[8-j*3,23-j*7,44-j*12]
            ink[tree]=[7,16,25]
            chars[tree]=letters('^/AV\\',grain[tree])
        m=(Y>=line)&(Y<roots+3)
        base[m]=[7-j*3,21-j*7,43-j*13]
        ink[m]=tint(grain[m]**2,[9,19,26])
        chars[m]=letters('^V.|/\\',grain[m])
    return base,ink,chars,rim

SKY, ROCK, SKY_CHARS, RIDGE = alpine()
sky_mask=ramp(0,44,RIDGE-Y)
ice_y=2*SHORE-Y+noise(12,74)*6.5+noise(55,100)*1.6
ice_x=X+noise(8,94)*5.2+noise(21,50)*3.
ice_crust=noise(8,46)+.42*noise(20,90)+.15*noise(98,110)
powder=ramp(.83,1.85,ice_crust)*ramp(744,1100,Y)*(.24+.76*ramp(0,350,abs(X-CX)))
scratches = noise(8,106)
mist=exp(-((Y-770)/56)**2)

def aurora(t):
    # Fold a curtain in depth. Each turn projects a second sheet of light.
    phase = TAU*t/20
    take = ramp(2.1,9.9,t)*(1-ramp(16.55,18.95,t))
    dawn = opening(t)
    field = np.zeros_like(SKY)
    rim = np.zeros_like(X)
    for sheet in range(2):
        u=np.linspace(-400,1490,1430)
        wave = u*.006 + phase*2 + sheet*2.3
        k=u*.012-3*phase+sheet*3
        x=u+92*sin(wave)+68*sin(k)+27*sin(u*.018+phase*2)
        h=225+sheet*148+78*sin(wave+.7)+34*cos(k+1.3)+14*sin(u*.019+phase*2.0)
        h+=take*(100+85*sin(wave))
        width=(168+57*cos(wave)+33*sin(.035*u+phase*3))*(1.-.26*sheet)
        strength=(.68+.28*cos(wave+phase)+.14*sin(k*4)+.12*sin(.33*u+phase*3)+.08*sin(.161*u-phase*6))
        strength*=1.-.39*sheet
        boundaries=np.r_[0,1+np.where(np.diff(np.sign(np.diff(x)))!=0)[0],len(x)-1]
        for a0,b0 in zip(boundaries,boundaries[1:]):
            a1=np.arange(a0,b0+1)
            if x[b0]<x[a0]: a1=a1[::-1]
            sl = np.where((X[0]>=x[a1[0]])&(X[0]<x[a1[-1]]))[0]
            if not len(sl):continue
            s=slice(sl[0],sl[-1]+1)
            top,fall,v=[np.interp(X[0,s],x[a1],arr[a1]).astype('f') for arr in (h,width,strength)]
            dy=top-Y[:,s]
            z=maximum(0,dy/fall)
            v=v*(1-.81*ramp(2.6+1.35*(1-X[0,s]/W),9.7,t)*(1-ramp(16.5,18.9,t)))
            v*= (.81+.19*sin(X[0,s]*.088+phase*4))
            crest=exp(-((X[0,s]-540-490*sin(phase*3.0-.98))/172)**2)
            v*=.93+.48*crest
            glow=exp(-z*(1.87-.22*dawn))*ramp(-18,14,dy)*v
            edge=exp(-(dy/10.)**2)*v
            field[:,s]+=dawn*first_light(glow,z)+tint(glow,[6,215,152])+tint(glow*ramp(.08,.65,z),[192,-92,213])+tint(edge,[91,176,163])
            rim[:,s]+=edge
    # A broad, distant veil of light seen through the principal folds.
    arc = 437 + 63*cos(.006*X+phase*2.0+.45)+24*sin(.013*X-phase)
    high = arc - Y
    mist = ramp(-12,21,high)*exp(-maximum(0,high)/91)
    veil = mist*(.64+.24*sin(.027*X+phase*3)+.12*sin(.27*X-phase*5))
    field+=tint((1-.78*take)*veil,[4,53,62])
    field+=tint((1-.77*take)*exp(-(high/7)**2),[16,45,66])
    field*=sky_mask[...,None]*(1+dawn*.23/(1+(field/97)**2))
    field+=tint(take*ramp(432,37,Y)*(.5+.5*cos(.009*X+phase)),[9,17,40])
    # The last chord draws a rose-tipped fold across both sides of the crown.
    reply = ramp(11.72,13.53,t)*(1-ramp(15.18,17.4,t))
    crease = 255 + 72*sin(.008*X+phase*3+.91) + 18*cos(.016*X-phase*4.2)
    distance = crease-Y
    travel = exp(-((X-(1200-361*(t-12.32)))/251)**2)
    rays = (.72+.23*cos(X*.076+phase*8)+.14*sin(X*.169-phase*4))
    intensity = reply*(.36+.84*travel)*rays*sky_mask*ramp(60,278,abs(X-540))
    fall = exp(-abs(distance)/94)*ramp(-11,8,distance)
    field += tint(intensity*fall,[11,115,112])
    field += tint(intensity*exp(-(distance/8)**2),[61,127,149])
    field += tint(intensity*exp(-((distance-81)/52)**2),[135,7,67])
    intensity=field[...,1]/125
    chars=np.where(intensity>.048,letters("..:!i|1I|",clip(intensity*.61+grain*.28)),SKY_CHARS)
    chars=np.where(rim>.21,letters('!*+%#',grain),chars)
    ambient = SKY+field*.39+blur(field,2.9)*.28
    return ambient,ROCK+field*1.42,chars

# A fir made of radial whorls, with small sprays along each limb.
def grow_fir():
    branches=[]
    for j in range(13):
        s=j/12
        y=243+371*s
        count=8+int(6*s)
        for i in range(count):
            angle=TAU*(i/count+j*.376)+R.normal(0,.09)
            L=(22+214*s**.89)*R.uniform(.78,1.13)
            f=np.linspace(.0,1,58)
            droop=(23+65*s)*R.uniform(.66,1.05)
            bend=R.uniform(-.18,.18)*f
            x=CX+f*L*cos(angle+bend)
            z=f*L*sin(angle+bend)
            y1=y+droop*(1.35*f-.39*f**5)+z*.125+R.normal(0,6)
            for sign in [-1,1]:
                angle2=angle+sign*R.uniform(.4,1.14)
                l=(.08+.18*s)*(1-f**2)*174+5
                r=rnd((11,len(f)))
                xx=x+l*r*cos(angle2)+R.normal(0,3,r.shape)
                zz=z+l*r*sin(angle2)+R.normal(0,3,r.shape)
                yy=y1+l*(.56*r-.34*r**5)+R.normal(0,4+3*s,r.shape)
                snow=(yy-y1<(-.2+rnd(1))*6.)&(f>.15)
                branches.append(np.array([xx,yy,zz,snow+0.,r,(0*f+sin(angle2))[None,:]+0*r]).reshape(6,-1))
    x,y,z,snow,r,shade=np.concatenate(branches,axis=1)
    # Keep each spray in world space. Snow clings to the upper surfaces.
    fog=R.standard_normal(len(z))
    branch_radius=np.hypot(x-CX,z)
    level=(y-z*.125-233-branch_radius*.32)/31.2
    tier=.5+.5*cos(TAU*(level-.20))
    crown=(y-z*.125-TIP)*.55+13+13*tier
    mask=(branch_radius<crown)&(np.arange(len(x))%3==1)
    cover=clip(.14+snow*.64+fog*.14)*(.57+.43*tier)
    pine=(.46+.34*r+.11*shade)*(.54+.46*tier)
    return np.array([a[mask] for a in (x-CX,y-z*.125,z,cover,pine)],'f')

Boughs = grow_fir()
island = ((X-CX)/328)**2+((Y-735)/24)**2 +noise(20,45)*.088
pips=R.uniform(0,TAU,X.shape)

def camera(t):
    # A slow move across the ice, with a longer exhale on the return.
    push = (.22 * ramp(.05,5.95,t) + .19 * ramp(5.9,10.88,t)
            + .59 * ramp(10.9,14.43,t)) * (1-ramp(14.65,18.94,t))
    zoom = 1 + .404 * push
    axis = CX + 20 * sin(t*TAU/20)**3
    water = SHORE + 151 * push
    return zoom, axis, water


def turn(t):
    # Turn the boughs, lights and silk together.
    angle = TAU*t/20
    return angle - .60*sin(angle) + .13*sin(2*angle)


def project(x, y, z, t):
    zoom, axis, water = camera(t)
    angle = turn(t)
    depth = x*sin(angle) + z*cos(angle)
    side = x*cos(angle) - z*sin(angle)
    scale = zoom / (1 - depth*zoom/4200)
    return axis + side*scale, water + (y-SHORE+.15*depth)*scale, depth


def pine(t):
    xx,yy,zz,coat,needle = Boughs
    x,y,z = project(xx,yy,zz,t)
    # Splat each tip into four adjacent cells. A soft depth test
    # keeps the horizon clear through gaps between the branches.
    u,v = x / CW - .5, y / CH - .5
    i,j = u.astype('i'),v.astype('i')
    du,dv = u-i,v-j
    idx=j*COLS+i
    total=np.zeros((4,ROWS*COLS),'f')
    dz=exp(z/14)
    for k,w in [(0,(1-du)*(1-dv)),(1,du*(1-dv)),(COLS,(1-du)*dv),(COLS+1,du*dv)]:
        locations=idx+k
        for m,values in enumerate((w,w*dz,w*dz*coat,w*dz*needle)):
            total[m]+=np.bincount(locations,weights=values,minlength=X.size)
    count,depth,c,n=total.reshape(4,ROWS,COLS)
    zoom,axis,water=camera(t)
    trunk=ramp(14,3,abs(X-axis))*ramp(water+2,water-8,Y)*ramp(water-550*zoom,water-515*zoom,Y)
    mask=maximum(trunk,1-exp(-count*1.23))
    d=np.where(count>.045,14*np.log(depth/(count+.0001)+.0001),-420.)
    top=clip((d-np.roll(d,1,axis=0))/48)
    side=clip((d-np.roll(d,1,axis=1))/45)
    edge=clip((d-np.roll(d,-1,axis=0))/72)
    shade=.10+.96*top+.22*side+.16*edge
    frost=clip((.21+c/(depth+.00001))*(.38+1.22*shade))
    lush=(n/(depth+.00001))*(.46+shade*.75)
    density=clip(.01+.32*lush+.58*frost+.38*grain)
    chars=letters("./v&X%W#@*",density)
    return mask,d,frost,lush,chars


def north_star(t, character="*"):
    # The sky lends its light to the fir.
    x, y = position(t)
    return x, y, character


def spiral(u, t):
    # Wind from the lowest bough up to the crown.
    angle = TAU * (3.65 * u - .02 * sin(TAU * u)) - turn(3.34)
    radius = (1 - u) ** .87 * (237 + 9 * sin(15 * u))
    x = radius * cos(angle)
    z = radius * sin(angle)
    drape = (13 * sin(2 * angle) + 6 * sin(5 * angle)) * (1 - u)
    y = 654 - 416 * u + drape
    return project(x, y, z, t)


def position(t):
    if t < .99:
        lift = ramp(.045, 1., t)
        return CX - 29 * ramp(.38, 1, t), 1420 - 196 * lift

    if t < 3.34:
        f = ramp(.99, 3.34, t)
        x, y, z = spiral(0, t)
        bend = 166 * sin(TAU * f) * (1 - f)
        return CX - 29 + (x - CX + 29) * f - bend, 1224 + (y - 1224) * f

    if t < 10.45:
        x, y, z = spiral(clip((t - 3.34) / 7.11), t)
        return x, y

    if t < 18.25:
        rise = ramp(10.45, 11.18, t)
        settle = ramp(11.47, 11.67, t)
        height = 238 - 57 * rise + 17 * settle
        return project(0, height, 0, t)[:2]

    zoom, axis, water = camera(t)
    f = ramp(18.84, 19.45, t)
    return axis, (water+546*zoom)*(1-f) + 1420*f


def starlight(t):
    # A brief glint of gold on the highest branch.
    dawn = ramp(11.57, 11.78, t)
    dusk = ramp(17.48, 18.27, t)
    return dawn * (1 - dusk)


def illuminate(t, height, snow, needles):
    # Warm light reaches the snow a little later.
    distance = (height - TIP) / 540
    first_light = t - 1.03 * distance
    glow = ramp(11.67, 12.13, first_light)
    wave = glow * (1 - ramp(16.65, 18.24, t))

    moonlight = [101, 164, 207]
    candlelight = [223, 172, 109]
    color = mix(moonlight, candlelight, wave)
    return wave, mix(needles, color, snow ** 2.35)


def trace(x,y,power,spread=1.):
    dots=np.zeros(X.shape,'f')
    u=x/CW-.5
    v=y/CH-.5
    i=np.floor(u).astype(int)
    j=np.floor(v).astype(int)
    for dx,wx in [(0,1-(u-i)),(1,u-i)]:
        for dy,wy in [(0,1-(v-j)),(1,v-j)]:
            m=(j+dy>=0)&(j+dy<ROWS)&(i+dx>=0)&(i+dx<COLS)
            np.add.at(dots,(j[m]+dy,i[m]+dx),(power*wx*wy)[m])
    return blur(dots,spread) if spread else dots

def weave(t,DEPTH,FIR):
    # Travel from the foot of the fir to the last needle.
    u=np.linspace(0,1,1200)
    x,y,z=spiral(u,t)
    head=(t-3.34)/7.11
    front=ramp(-.008,.005,head-u)
    back=1-ramp(16.45,18.33,t+.35*u)
    release=ramp(16.48,18.55,t+.35*u)
    x+=release**2*(430+275*sin(6*u))
    y-=release*(96+157*u)
    j,i=(y/CH).astype(int).clip(0,ROWS-1),(x/CW).astype(int).clip(0,COLS-1)
    depth=DEPTH[j,i]
    weight=ramp(-17,9,z-depth)*(1-.92*ramp(-6,-38,z))
    weight*=1-.62*FIR[j,i]*(z<0)
    weight*=1-.66*(1-FIR[j,i])*ramp(0.,.77,u)
    weight*=1-.56*(1-FIR[j,i])*(1-release)
    flicker=.78+.17*sin(58*u-TAU*t*.25)+.11*cos(238*u+TAU*t*.6)
    alpha=front*back*(.025+.975*weight)*flicker
    speed=np.hypot(np.gradient(x)/CW,np.gradient(y)/CH)
    cord=trace(x,y,alpha*speed,.39)
    wire=trace(x,y+7*cos(119*u+t*2),alpha*speed*(.6+.4*cos(395*u)),.32)
    cloth=trace(x,y-9,alpha*speed,1.27)
    if 1.65<t<10.16:
        f=np.linspace(0,1,620)
        k=ramp(1.65,3.45,t)
        l=ramp(7.87,10.16,t)
        xx=-110+f*(911+110*sin(2.4*t)*(1-f)) + sin(8*f+t)*70*sin(pi*f)
        yy=179+430*f+145*sin(f*TAU+t*.53)*sin(pi*f)-l*360*f
        x0,y0,_=spiral(max(0.,head),t)
        xx+=f**3*(x0-xx[-1])
        yy+=f**3*(y0-yy[-1])
        a=clip((k-f+.15)/.15)*ramp(0,.08,k)*(1-l)*(.73+.19*sin(12*f-t))
        a*=1-.88*FIR[(yy/CH).astype(int).clip(0,ROWS-1),(xx/CW).astype(int).clip(0,COLS-1)]
        ds=np.hypot(np.gradient(xx)/CW,np.gradient(yy)/CH)
        cord+=trace(xx,yy,a*ds,.6)
        cloth+=trace(xx,yy-17,a*ds,2.3)*1.8
    sunset=ramp(11.69,12.92,t-(Y-185)/860)*(1-ramp(16.35,17.85,t))
    silk = mix(tint(cord,[72,389,328])+tint(cloth,[1,209,134]),
               tint(cord,[217,111,12])+tint(cloth,[66,60,4])+tint(wire,[491,242,47]),sunset*.86)
    return silk,cord

def forest():
    silhouette = np.zeros_like(X)
    r=np.random.default_rng(417)
    for i in range(80):
        x=r.uniform(-10,W+10)
        ht=r.uniform(29,123)*(1+.41*abs(x-CX)/540)
        dy=Y-724+ht
        w=dy*.21*(.7+.3*cos(dy/4))
        silhouette=maximum(silhouette,ramp(-5,2,w-abs(X-x))*ramp(0,6,dy))
    return blur(silhouette.astype('f'),.38)

timberline=forest()

def background(t, height):
    zoom,axis,water=camera(t)
    field,ink,chars=aurora(t)
    dx=(1-cos(t*TAU/20))*16
    stretch = 1+.33*(zoom-1)
    world_x = 540+(X-540)/stretch + dx
    world_y = Y*SHORE/water
    # Keep glyphs on the original grid as the camera advances.
    field=remap(field,world_x,world_y)
    ink=remap(ink,world_x,world_y)
    m=world_y < RIDGE[np.clip((world_x//CW).astype(int),0,COLS-1)]
    stars=letters("..:!i|1I|",clip(ink[...,1]/280+grain*.27))
    accents=(ink[...,1]>39)&(grain>.755)
    stars[accents]=letters("1+0:1*0", (grain[accents]-.755)/.245)
    chars=np.where(m,stars,letters(" .^/VwX",clip(ink[...,1]/115+grain*.32)))
    # Mist between the far slopes and a ragged line of spruce.
    fog=exp(-((world_y-614)/76)**2)
    field+=tint(fog,[6,15,21])+opening(t)*tint((1-m)*exp(-((world_y-500)/185)**2),[6,16,21])
    timber=remap(timberline,world_x+dx*.47,world_y)
    field=mix(field,[3,10,20],timber)
    ink=mix(ink,tint(grain,[9,19,26]),timber)
    chars=np.where(timber>.4,letters('/^V|',grain),chars)
    return field,ink,chars


def landscape(t):
    zoom,axis,water=camera(t)
    height=SHORE+(Y-water)/zoom
    field,ink,chars=background(t,height)
    FIR,DEPTH,SNOW,NEEDLE,FIR_CHARS=pine(t)
    wrap=ramp(-.035,.085,(t-3.34)/7.11-(675-height)/448+.06)*(1-ramp(16.57,18.25,t))
    needles=tint(NEEDLE,[11,55,68])+tint(wrap*NEEDLE,[10,141,37])
    wave,lit_fir=illuminate(t,height,SNOW,needles)
    shore=remap(island,(X-axis)/zoom+CX,height)
    d=ramp(1.15,.66,shore)
    field=mix(field,tint(1-shore*.36,[37,67,89])+tint(wave*exp(-((X-axis)/153)**2),[80,53,5]),d)
    ink=mix(ink,tint(.47+.54*grain,[120,172,201]),d)
    chars=np.where(d>.42,letters("~-=*+%",grain),chars)
    chars=np.where(FIR>.36,FIR_CHARS,chars)
    shade=clip(.18+.81*NEEDLE-.36*SNOW)
    field=mix(field,tint(shade,[4,20,28])+tint(SNOW,[10,22,36])+tint(wrap*shade,[2,45,16])+tint(wave*SNOW**2,[40,13,1]),FIR)
    ink=mix(ink,lit_fir+opening(t)*tint(SNOW**1.3+.32*NEEDLE,[51,117,143]),FIR)
    silk,cord=weave(t,DEPTH,FIR)
    field+=silk*.29+blur(silk,2.15)*.24
    ink+=silk*1.42
    sel=cord>.24
    chars[sel]=letters('+*%#',grain[sel])
    beads=lanterns(t,DEPTH)
    field+=beads*.23+blur(beads,1.0)*.39
    ink+=beads*1.37
    chars[beads[...,0]>98]=letters('o*O@#',grain[beads[...,0]>98])
    under = wave * exp(-((height-718)/29)**2-((X-axis)/(230*zoom))**2)
    field += tint(under * (.66+.28*cos(X/29)),[120,63,6])
    # Ice plates slide at different rates in perspective.
    a=t*TAU/20
    current=X*.017+Y*.031+sin(X*.037+3*a)+3*a
    surge=exp(-((t-12.8-(Y-water)/448)/.33)**2)
    drift=(Y-water)/560
    ry=2*water-Y+(ice_y+Y-2*SHORE)*(.57+.64*drift)
    ry+=sin(current)*(4.4+8*surge)*drift
    rx=X+(ice_x-X)*(.56+drift)+drift*(5*sin(Y*.079+3*a)+3*cos(current+4*a))
    m=Y>=water
    reflected=remap(field,rx,ry)
    refl_ink=remap(ink,rx,ry)
    powder_now=remap(powder,X-67*sin(a)*drift,SHORE+(Y-water)/zoom**1.6)
    ice_mist=exp(-((Y-water-14)/48)**2)
    clarity=clip(.77-.24*drift+.078*scratches-.7*powder_now+.09*sin(current))
    lake=tint(1+ice_mist,[3,9,20])+tint(ice_mist*(.1+grain**6),[10,21,29])+tint(powder_now,[52,78,109])
    lake+=blur(reflected*clarity[...,None],1.8)*(.18+.135*opening(t))
    lake+=tint(surge*exp(-((X-axis)/290)**2)*(.5+.5*grain),[45,23,5])
    field[m]=(lake+reflected*clarity[...,None])[m]
    ink[m]=(tint(powder_now*.74+grain**7*.21,[78,146,188])+refl_ink*clarity[...,None])[m]
    chars[m]=letters(' .:-=~+*#',grain*.33+powder_now*.49+refl_ink[...,1]/375)[m]
    if .91<t<2.56:
        k=(t-.91)/1.65
        dist=np.hypot(X-CX+29,(Y-1224)*3.35)
        oval=exp(-((dist-285*k**.75)/13)**2)*(1-k)**1.7
        field+=tint(oval,[109,177,195])
        ink+=tint(oval,[254,274,221])
        chars[oval>.11]=ord('-')
    return typeset(chars,ink,field),FIR,DEPTH

# Each amber light and ruby bauble stays pinned to its own branch.
rng=np.random.default_rng(2351)
def decorate():
    x,y,z = Boughs[:3]
    shell=np.hypot(x,z)/(.51*(y-TIP)+4)
    candidates=np.where((shell>.77)&(y>253)&(y<688))[0]
    picks=[]
    for j in rng.choice(candidates,6400,replace=False):
        q=np.array([x[j],y[j],z[j]])
        if picks and np.min(np.sum((np.asarray(picks)-q)**2,axis=1))<30**2:
            continue
        picks.append(q)
        if len(picks)>=372:break
    return np.array(picks).T

bulbs=decorate()
h=(bulbs[1]-225)/444
ruby=(np.arange(len(h))%8==0)
times=rng.uniform(0,TAU,len(h))

def jewels(t,depth):
    x,y,z=project(*bulbs,t)
    surface=blur(np.maximum(depth,0).astype('f'),.85)/(blur((depth>-400).astype('f'),.85)+.001)
    d=cv.remap(surface,(x/CW-.5).astype('f')[:,None],(y/CH-.5).astype('f')[:,None],cv.INTER_LINEAR)[:,0]
    seen=ramp(-47,-3,z-d)*ramp(-23,21,z)
    fire=ramp(11.66,12.26,t-h*.88)*(1-ramp(16.65,18.0,t))
    wrap=ramp(3.7,4.55,t-(1-h)*6.85)*(1-ramp(16.6,18.0,t))
    shine=.5+.5*sin(times+TAU*.55*t)
    return x,y,seen*(.14*wrap+.92*fire)*(.45+.55*shine**3)

def lanterns(t,depth):
    x,y,p=jewels(t,depth)
    warm=trace(x,y,p*~ruby,.37)
    red=trace(x,y,p*ruby,.64)
    return tint(warm,[532,232,50])+tint(red,[1120,12,24])


def stamp(buf,x,y,color,texture):
    h,w=texture.shape[:2]
    i,j=int(round(x))-w//2,int(round(y))-h//2
    x1,x2=max(0,i),min(W,i+w)
    y1,y2=max(0,j),min(buf.shape[0],j+h)
    if x2>x1 and y2>y1:
        buf[y1:y2,x1:x2]+=tint(texture[y1-j:y2-j,x1-i:x2-i],color)

@functools.lru_cache(None)
def sparkle(r,arms=4):
    y,x=np.mgrid[-r:r+1,-r:r+1].astype('f')
    d=np.hypot(x,y)
    core=exp(-(d/(.11*r+.32))**2)
    ray=np.zeros_like(x)
    for a in np.arange(arms//2)*TAU/arms:
        width=r*.026+.38
        ray=maximum(ray,exp(-((x*cos(a)-y*sin(a))/width)**2)*clip(1-d/r)**1.96)
    return core+.92*ray+exp(-d/(r*.37))*.2

def point(buf,x,y,color,tex):
    # Bilinear subpixel motion preserves long, slow drifts.
    i,j=math.floor(x),math.floor(y)
    for a,w in [(i,1-x+i),(i+1,x-i)]:
        for b,v in [(j,1-y+j),(j+1,y-j)]:
            stamp(buf,a,b,np.asarray(color)*max(0,w*v),tex)

stars=[(x,y,int(3+17*rnd()**4),rnd()*TAU,R.integers(2,10),rnd()) for x,y in rnd((550,2))*[1080,630] if y<RIDGE[int(x/CW)]-10]
snowflakes=[(x,y,rnd(),i%3+1,TAU*rnd(),R.integers(1,4)) for i,(x,y) in enumerate(rnd((340,2))*[1080,VIEW])]
def weather(buf,t,FIR,DEPTH):
    zoom,axis,water=camera(t)
    p=t*TAU/20
    for x,y,r,q,k,v in stars:
        x=(x-540-(1-cos(p))*16)*(1+.33*(zoom-1))+540
        y=y*water/SHORE
        if not 0<=x<W:continue
        b=(.35+.65*v)*(.55+.45*cos(k*p+q)**4)*(1-FIR[int(y/CH),int(x/CW)])
        stamp(buf,x,y,[148*b,196*b,263*b],sparkle(r))
    for x,y,z,n,a,k in snowflakes:
        y=(y+n*t*VIEW/20)%VIEW
        x=(x+48*sin(k*p+a)+25*cos(2*p+z))%W
        fade=ramp(0,18,y)*ramp(VIEW,VIEW-18,y)
        b=fade*(.24+.69*z+.23*cos(k*p+a)**2)*(.44+.21*n)
        point(buf,x,y,[185*b,218*b,237*b],sparkle(int(4+z**4*n*5),6))
    # The nearest flakes pick up the same warm spill as the snow.
    for k in range(11):
        y=(200+351*k+2*t*VIEW/20)%VIEW
        x=(119+203*k+94*sin(p*2+4*k))%W
        edge=ramp(0,95,y)*ramp(VIEW,VIEW-120,y)
        warm=starlight(t)*exp(-((x-CX)/280)**2-((y-484)/330)**2)
        color=mix([152,184,210],[255,192,105],warm)
        point(buf,x,y,color*edge*.72,sparkle(16+k%5,6))
        point(buf,x,y,color*edge*.12,gaussian(14))
    x,y,power=jewels(t,DEPTH)
    for j in np.where(power>.04)[0]:
        if ruby[j]:
            r=round((7+6*h[j])*zoom)
            point(buf,x[j],y[j],np.array([330,12,14])*power[j],gaussian(r+5))
            point(buf,x[j]-2,y[j]-3,np.array([346,206,147])*power[j],sparkle(8))
        else:
            point(buf,x[j],y[j],np.array([324,207,61])*power[j],sparkle(16 if j%3 else 24))
            if power[j]>.8 and j%6==0:
                point(buf,x[j],y[j],np.array([372,294,143])*(power[j]-.8)*3.8,sparkle(43))


def gleam(buf,x,y,r,b):
    if b<.001:return
    point(buf,x,y,[540*b,329*b,101*b],sparkle(r,6))
    point(buf,x,y,[155*b,104*b,42*b],sparkle(r*2,6))
    stamp(buf,x,y,[175*b,87*b,17*b],halo)
    stamp(buf,x,y,[84*b,36*b,4*b],halo2)

@functools.lru_cache(None)
def gaussian(r):
    y,x=np.mgrid[-r:r+1,-r:r+1].astype('f')
    return exp(-5*(x*x+y*y)/(r*r))
halo=gaussian(42)
halo2=gaussian(147)

def traveler(buf,t):
    x,y,character=north_star(t)
    zoom,axis,water=camera(t)
    if character == "*" and t<18.25:
        b=ramp(11.58,11.76,t)*(1-ramp(17.56,18.22,t))
        stamp(buf,x,y,[242*b,157*b,48*b],sparkle(112,6))
    # A handful of tiny glints peel away from the crown.
    if 11.67<t<12.99:
        f=(t-11.67)/1.32
        for k in range(31):
            a=k*2.4
            rad=(27+97*(.5+.5*sin(k*19)))*(1-(1-f)**3)
            px=axis+rad*zoom*cos(a)
            py=y+rad*zoom*sin(a)+76*f*f
            strength=(1-f)**1.6*(.61+.39*cos(a+f*22))
            point(buf,px,py,np.array([350,227,87])*strength,sparkle(9+k%8,6))
    if .04<t<11.49:
        u=np.linspace(max(0,t-.48),t,125)
        xx,yy=np.array([position(a) for a in u]).T
        depth=np.array([spiral((q-3.34)/7.11,q)[2] if 3.34<q<10.45 else 1. for q in u])
        through=.2+.8*ramp(-43,0,depth)
        for j,(a,b) in enumerate(zip(xx,yy)):
            v=(j/125)**2 * clip(np.hypot(xx[0]-xx[-1],yy[0]-yy[-1])/82)
            stamp(buf,a,b,np.array([27*v,16*v,4*v])*through[j],sparkle(9))
        for j in range(0,125,4):
            f=1-j/125
            point(buf,xx[j]+23*f*sin(148*u[j]),yy[j]+39*f*cos(237*u[j]),np.array([272,166,40])*(1-f)**1.6*through[j],sparkle(9))
    # A trail of points moves away from the ice as the star gathers speed.
    if .52<t<4.8:
        for k in range(55):
            j = .49 + k*.056
            age=t-j
            if 0.0<age<1.31:
                xx,yy=position(j)
                power=(1-age/1.31)**1.8 * (.6+.4*cos(age*17+k))
                drift=age*sin(k*17)*66
                point(buf,xx+drift,yy-62*age*abs(cos(11*k)),
                      np.array([431,250,85])*power,sparkle(7+k%8,6))
    shade=1.
    if 3.34<t<10.45:
        z=spiral((t-3.34)/7.11,t)[2]
        shade=.23+.77*ramp(-39,0,z)
    if t<18.25:
        peak=exp(-((t-11.82)/.19)**2)
        r=int(24+starlight(t)*41+peak*47)
        gleam(buf,x,y,r,shade*(.13+.87*ramp(0,.36,t))*(1-ramp(17.54,18.25,t))*(1+.29*peak))
        if t>3.34:
            gleam(buf[:VIEW],x,2*water-y,max(8,int((24+41*ramp(11.57,11.78,t))*.64)),.50*shade*ramp(3.34,3.67,t))
    else:
        fade=ramp(19.12,19.55,t)
        gleam(buf,x,y,round(41-17*fade),(.50+.37*ramp(18.25,18.82,t))*(1-fade)+.13*fade)

def bloom(buf):
    small=cv.resize(buf,(270,480),interpolation=cv.INTER_AREA)
    hot=minimum(178,maximum(0,small-94))
    haze=blur(hot,1.25)*.38+blur(hot,5.6)*.39
    low=cv.resize(hot,(90,160),interpolation=cv.INTER_AREA)
    haze+=cv.resize(blur(low,6),(270,480))*.34
    buf+=cv.resize(haze,(W,H))
    return np.clip(buf,0,255).astype(np.uint8)

@functools.lru_cache(None)
def editor_pages():
    from pygments import lex
    from pygments.lexers import PythonLexer
    from pygments.token import Token as T
    lines=Path(__file__).read_text().splitlines()
    size=21
    face=ImageFont.truetype(FONT,size)
    advance=face.getlength('M')
    step=31
    pane=H-VIEW-44
    paper=Image.new('RGB',(W,step*(len(lines)+24)),(7,13,24))
    pen=ImageDraw.Draw(paper)
    palette=[(T.Comment,'#5B7C93'),(T.Keyword,'#F29B94'),(T.Name.Function,'#8EC6FF'),
             (T.Name.Builtin,'#8BDCC8'),(T.Number,'#ECC48C'),(T.String,'#ACE3A0'),
             (T.Operator,'#94AFC9'),(T.Punctuation,'#90A9C2')]
    anchor=next(i for i,l in enumerate(lines) if l.startswith('def north_star('))
    left=round(CX-advance*(lines[anchor].index('*')+.5))
    for i,line in enumerate(lines):
        base=step*i+18
        pen.text((left-24,base),str(i+1),font=face,anchor='rm',fill='#3B516A')
        col=0
        for token,txt in lex(line,PythonLexer()):
            if not txt.strip():
                col+=len(txt)
                continue
            color=next((color for kind,color in palette if token in kind),'#C1CFDF')
            if i==anchor:txt=txt.replace('*',' ')
            pen.text((left+col*advance,base),txt,font=face,anchor='lm',fill=color)
            col+=len(txt)
    bar=Image.new('RGB',(W,44),(12,23,38))
    pen=ImageDraw.Draw(bar)
    pen.line((0,0,W,0),fill='#23394B')
    pen.text((23,23),'north_star.py',font=ImageFont.truetype(FONT,20,1),fill='#D4E5F2',anchor='lm')
    pen.text((1056,23),'running  ·  30 fps',font=face,anchor='rm',fill='#82C6BC')
    pen.ellipse((805,18,813,26),fill='#62E4B2')
    indices=[next(i for i,l in enumerate(lines) if l.startswith('def '+name+'('))-anchor for name in ['spiral','position','starlight','trace','weave']]
    return np.asarray(paper)[anchor*step:],np.asarray(bar),indices

def editor(image,t):
    paper,bar,(spiral_line,position_line,light_line,trail_line,coil_line)=editor_pages()
    def scroll(time):
        row = spiral_line * ramp(1.1,3.3,time)
        row += (position_line-spiral_line) * ramp(3.55,6.28,time)
        row += (light_line-position_line) * ramp(6.72,10.28,time)
        row += 3 * ramp(12.22,15.38,time)
        return row * (1-ramp(16.7,18.58,time)) * 31 - 13
    pos=scroll(t)
    speed=abs(scroll(t+1/60)-scroll(t-1/60))
    y0=int(np.floor(pos))
    rows=(y0+np.arange(H-VIEW-44)).clip(0)
    slab=paper[rows].astype('f')
    slab+= (pos-y0)*(paper[rows+1].astype('f')-slab)
    if speed>1:
        slab=cv.GaussianBlur(slab,(1,31),sigmaX=0.01,sigmaY=max(.15,speed*.128))
    active=round(2*ramp(.6,1.12,t)+2*ramp(3.8,6.5,t)+4*ramp(7,10,t)+3*ramp(11.7,13.4,t))
    active*=1-ramp(16.9,18.6,t)
    y=14+round(active*31)
    slab[y:y+31]+=[8,17,25]
    slab[:13]*=np.linspace(0,1,13)[:,None,None]
    slab[-45:]*=np.linspace(1,.15,45)[:,None,None]
    image[VIEW:VIEW+44]=bar
    image[VIEW+44:]=slab
    opacity=1-ramp(.035,.22,t)+ramp(19.29,19.46,t)
    stamp(image,CX,1420,np.array([255,193,84])*opacity,sparkle(11,6))

def exposure(frame):
    t=(frame%600)/30
    image=np.zeros((H,W,3),'f')
    image[:VIEW],fir,depth=landscape(t)
    weather(image[:VIEW],t,fir,depth)
    editor(image,t)
    traveler(image,t)
    return bloom(image)

def render(frame):
    # Integrate a 216-degree shutter at 90 Hz and export at 30 fps.
    earlier = exposure(frame - .2)
    centre = exposure(frame)
    later = exposure(frame + .2)
    return cv.addWeighted(cv.addWeighted(earlier, .5, later, .5, 0),
                          2/3, centre, 1/3, 0)


def opening(t):
    # Carry the colored light over the cut, then pass it to the tree.
    return .78 * (1 - ramp(1.18, 4.87, t) + ramp(17.84, 19.95, t))


def first_light(glow,z):
    return (tint(glow*(1-ramp(.12,.62,z)),[0,119,19])
            + tint(glow*ramp(.15,.67,z),[153,19,124]))


if __name__=='__main__':
    for arg in sys.argv[1:]:
        im=render(int(arg))
        Image.fromarray(im).save('work/f'+arg+'.png')
