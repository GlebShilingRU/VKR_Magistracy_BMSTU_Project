"""U-Net 256, PatchGAN 70×70 и функции вычисления качества для батча."""
import torch
from torch import nn
import torch.nn.functional as F
from . import config as C
from .vendor.pix2pix import networks as upstream

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEVICE.type=="cuda"
if not CUDA:
    torch.set_num_threads(min(4, C.THREADS))
else:
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

def amp():
    return torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=CUDA)

def batch_xy(batch):
    xy = batch.to(DEVICE,non_blocking=True).permute(0,3,1,2).float().div_(255.)
    return xy[:,:3].contiguous(memory_format=torch.channels_last),xy[:,3:]

def gray(x):
    return x[:,0:1]*0.299 + x[:,1:2]*0.587 + x[:,2:3]*0.114

def source(x,method):
    if method=="U-Net Gray":
        x = gray(x).expand(-1,3,-1,-1)
    return (2*x-1).contiguous(memory_format=torch.channels_last)

def UNet(width=None):
    net=upstream.UnetGenerator(3,1,8,ngf=width or C.CHANNELS,norm_layer=nn.BatchNorm2d,use_dropout=True)
    upstream.init_weights(net,"normal",0.02)
    return net

def discriminator():
    net=upstream.NLayerDiscriminator(4,ndf=C.CHANNELS,n_layers=3,norm_layer=nn.BatchNorm2d)
    upstream.init_weights(net,"normal",0.02)
    return net

def gpu_model(net):
    return net.to(DEVICE,memory_format=torch.channels_last)

def scores(a,b):
    """SSIM по Wang, гауссово окно 11×11 без границ, PSNR и MAE в [0,1]."""
    a,b = a.float(),b.float()
    u=torch.arange(-5,6,device=a.device,dtype=torch.float32)
    g=torch.softmax(-u.square()/(2*1.5**2),0)
    # Центрирование до свёртки уменьшает потерю точности на гладких участках.
    ma,mb=a.mean((2,3),keepdim=True),b.mean((2,3),keepdim=True)
    x,y=a-ma,b-mb
    stacked=torch.cat([x,y,x*x,y*y,x*y],0)
    # Две одномерные свёртки. Для небольших дисперсий нужна точность FP32.
    with torch.backends.cudnn.flags(enabled=True,benchmark=False,allow_tf32=False):
        z=F.conv2d(stacked,g.view(1,1,1,11))
        mx,my,xx,yy,xy=F.conv2d(z,g.view(1,1,11,1)).chunk(5)
    vx=(xx-mx.square()).clamp_min(0)
    vy=(yy-my.square()).clamp_min(0)
    cov=xy-mx*my
    mx,my=mx+ma,my+mb
    ssim=((2*mx*my+0.01**2)*(2*cov+0.03**2)/
          ((mx.square()+my.square()+0.01**2)*(vx+vy+0.03**2)))
    delta=(a-b).flatten(1)
    psnr=-10*torch.log10(delta.square().mean(1))
    return torch.stack([ssim.clamp(-1,1).flatten(1).mean(1),psnr,delta.abs().mean(1)],dim=1)

@torch.inference_mode()
def predict(method,x,model=None):
    if method==C.METHODS[0]:
        return gray(x)
    if method==C.METHODS[1]:
        return 1-gray(x)
    with amp():
        y=model(source(x,method))
    return y.float().add_(1).mul_(0.5).clamp_(0,1)

