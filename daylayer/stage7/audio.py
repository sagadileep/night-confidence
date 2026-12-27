"""own quiet sound: a low pad, a sweep when the night opens, one soft tone when the light comes"""
import numpy as np; from scipy.signal import butter,sosfilt; from scipy.io import wavfile
SR=48000; A,B,C,D,E=10.4,10.8667,7.8,4.4,5.8; L=A+B+C+D+E; n=int(L*SR); t=np.arange(n)/SR; g=np.random.default_rng(2); o=np.zeros((n,2)); lp=lambda x,f:sosfilt(butter(2,f,'low',fs=SR,output='sos'),x); bp=lambda x,a,b:sosfilt(butter(2,(a,b),'band',fs=SR,output='sos'),x)
f=lambda m:440*2**((m-69)/12)
CH=[(0,[33,45,52,57]),(1.3,[33,45,52,59,64]),(7.6,[29,41,53,57,60,64]),(A,[33,45,57,60,64]),(A+4,[29,41,53,57,60]),(A+8,[31,43,55,59,62]),(A+B,[33,45,57,60,64,71]),(A+B+4.5,[29,41,53,57,60,67]),(A+B+C,[31,43,55,59,62]),(A+B+C+D,[36,48,55,60,64,67])]
for i,(s,N) in enumerate(CH):
    e=CH[i+1][0] if i+1<len(CH) else L; env=np.clip((t-s+.5)/1.1,0,1)*np.clip((e+.6-t)/1.1,0,1); env=env**1.5
    for j,m in enumerate(N):
        for k,dt in enumerate((-.06,.07)): o[:,k]+=env*(np.sin(2*np.pi*f(m+dt)*t+j)+.28*np.sin(4*np.pi*f(m+dt)*t+j*2))*(.085 if m<45 else .042)
def hit(s,x,p=0.,v=1.): i=int(s*SR); x=x[:max(n-i,0)]*v; o[i:i+len(x),0]+=x*(1-max(p,0)); o[i:i+len(x),1]+=x*(1+min(p,0))
u=np.arange(int(3*SR))/SR; bell=lambda m,d:np.sin(2*np.pi*f(m)*u)*np.exp(-u/d)*np.clip(u/.004,0,1)+.3*np.sin(2*np.pi*f(m)*2.01*u)*np.exp(-u/d*2)*np.clip(u/.004,0,1)
thud=np.sin(2*np.pi*(46*u+18*(1-np.exp(-u*22))/22*2.2))*np.exp(-u/.28); wh=lambda d,a,b: bp(g.normal(0,1,int(d*SR)),a,b)*np.sin(np.pi*np.linspace(0,1,int(d*SR)))**2
hit(4.8,bell(76,.8),.35,.1); hit(7.86,bell(69,1.),.4,.07); c=A+B; d=c+C; e=d+D; hit(A+1+2.93,bell(76,.6),.3,.05); hit(d+.6,bell(76,.8),.3,.08); hit(e+2.6,bell(60,1.8),0,.06); hit(e+2.6,bell(67,1.8),0,.05)
o=np.dstack([lp(o[:,k],9000) for k in(0,1)])[0]; r=np.zeros_like(o)
for d_,v in ((.031,.25),(.047,.2),(.083,.16),(.131,.12),(.211,.08)): k=int(d_*SR); r[k:]+=o[:-k][:,::-1]*v
o=o+r; o*=(np.clip(t/.4,0,1)*np.clip((L-t)/1.2,0,1))[:,None]; o=np.tanh(o/np.abs(o).max()*1.05)*.42; wavfile.write('a.wav',SR,(o*32767).astype(np.int16)); print(L,abs(o).max(),np.sqrt((o**2).mean()))
