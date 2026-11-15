import torch
import cv2
import numpy as np
from monai.networks.nets import UNet

ckpt = torch.load('D:/bone/proximal_femur_analysis_master/outputs/checkpoints/best_bone_model.pt', map_location='cpu', weights_only=False)
model = UNet(spatial_dims=2, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256), strides=((2, 2), (2, 2), (2, 2), (2, 2)), num_res_units=2, dropout=0.1)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

img = cv2.imread('D:/bone/proximal_femur_analysis_master/data/raw/valid/103_jpg.rf.Vk2Gr9fEs1myq5h0XVpq.jpg', cv2.IMREAD_GRAYSCALE)
gt = cv2.imread('D:/bone/proximal_femur_analysis_master/data/raw/valid/103_jpg.rf.Vk2Gr9fEs1myq5h0XVpq_gtmask.png', cv2.IMREAD_GRAYSCALE)

img_s = cv2.resize(img, (512, 512)) / 255.0
gt_s = (cv2.resize(gt, (512, 512), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

inp = torch.from_numpy(img_s).float().unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    out = model(inp)
    prob = torch.softmax(out, dim=1)[0, 1].numpy()
    pred_argmax = out.argmax(dim=1)[0].numpy().astype(np.uint8)

print('Prob stats: min=%.4f, max=%.4f, mean=%.4f, median=%.4f' % (prob.min(), prob.max(), prob.mean(), np.median(prob)))
print('Argmax bone count: %d (%.2f%%)' % (np.count_nonzero(pred_argmax), np.count_nonzero(pred_argmax)/pred_argmax.size * 100))
print('GT bone count: %d (%.2f%%)' % (np.count_nonzero(gt_s), np.count_nonzero(gt_s)/gt_s.size * 100))

# Check threshold at 0.5, 0.7, 0.9
for th in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    cnt = np.count_nonzero(prob > th)
    p = (prob > th).astype(np.float32)
    t = gt_s.astype(np.float32)
    dice = 2.0 * (p * t).sum() / (p.sum() + t.sum() + 1e-6)
    print(f'Thresh {th}: bone_cnt={cnt} ({cnt/prob.size*100:.1f}%), Dice vs GT={dice:.4f}')

# Save probability map as image
prob_img = (prob * 255).astype(np.uint8)
cv2.imwrite('D:/bone/test_prob_103.png', prob_img)
cv2.imwrite('D:/bone/test_pred_argmax_103.png', pred_argmax * 255)
print('Saved test_prob_103.png and test_pred_argmax_103.png')
