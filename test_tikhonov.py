import numpy as np
from preprocessing import find_set_pairs, load_pairs
from utils import score_model
from tikhonov import tikhonov as tikhonov_filter #changed the file name mid way
from skimage.restoration import denoise_tv_chambolle
from scipy.ndimage import gaussian_filter

names,noisy,gt=load_pairs(find_set_pairs("Confocal_FISH",fov=19))
n=len(noisy)
print('frames:',n)

methods={
    #'noisy':lambda x:x,
    #'gaussian s1':lambda x:gaussian_filter(x,sigma=1),
    #'gaussian s2':lambda x:gaussian_filter(x,sigma=2),
    'tikhonov lam3':lambda x:tikhonov_filter(x,lam=3),
    'tv w0.1':lambda x:denoise_tv_chambolle(x,weight=0.1),
    'tv w0.15':lambda x:denoise_tv_chambolle(x,weight=0.15),
}
for name,f in methods.items():
    s=np.array([score_model(f(noisy[i]),gt[i]) for i in range(n)])
    print(name,'PSNR:',float(s[:,0].mean()),'SSIM:',float(s[:,1].mean()))