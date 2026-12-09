import numpy as np, soundfile as sf, sys
from scipy.signal import fftconvolve, butter, sosfilt
x,sr=sf.read(sys.argv[1],always_2d=True); rng=np.random.default_rng(7)
L=int(0.6*sr); t=np.arange(L)/sr; out=[]
for c in range(2):
    n=rng.standard_normal(L)*np.exp(-t*6.9/0.45)
    n=sosfilt(butter(2,[250,8000],'bandpass',fs=sr,output='sos'),n)
    n=np.concatenate([np.zeros(int(.015*sr)),n])[:L]; n/=np.sqrt((n**2).sum())
    d=x[:,0]; out.append(d+0.13*fftconvolve(d,n)[:len(d)])
sf.write(sys.argv[2],np.stack(out,1),sr,subtype='PCM_24')
