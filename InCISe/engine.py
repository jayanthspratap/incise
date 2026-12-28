import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from PIL import Image, ImageFilter

import matplotlib.pyplot as plt

import models

imagenet_mean = np.array([0.485, 0.456, 0.406])
imagenet_std = np.array([0.229, 0.224, 0.225])

# preprocessing function
gamma = 3
LUT = ImageFilter.Color3DLUT.generate((11,11,11), lambda r, g, b: (r**gamma, g**gamma, b**gamma))

class Cache(list):
    def __init__(self, max_size=0):
        super().__init__()
        self.max_size = max_size

    def append(self, x):
        if self.max_size <= 0:
            return
        super().append(x)
        if len(self) > self.max_size:
            self.pop(0)


@torch.no_grad()
def run_one_image(img, tgt, model, device):
    x = torch.tensor(img)
    # make it a batch-like
    x = torch.einsum('nhwc->nchw', x)

    tgt = torch.tensor(tgt)
    # make it a batch-like
    tgt = torch.einsum('nhwc->nchw', tgt)

    bool_masked_pos = torch.zeros(model.patch_embed.num_patches)
    bool_masked_pos[model.patch_embed.num_patches//2:] = 1
    bool_masked_pos = bool_masked_pos.unsqueeze(dim=0)
    valid = torch.ones_like(tgt)

    if model.seg_type == 'instance':
        seg_type = torch.ones([valid.shape[0], 1])
    else:
        seg_type = torch.zeros([valid.shape[0], 1])

    feat_ensemble = 0 if len(x) > 1 else -1
    _, y, mask = model(x.float().to(device), tgt.float().to(device), bool_masked_pos.to(device), valid.float().to(device), seg_type.to(device), feat_ensemble)
    y = model.unpatchify(y)
    y = torch.einsum('nchw->nhwc', y).detach().cpu()

    output = y[0, y.shape[1]//2:, :, :]
    output = torch.clip((output * imagenet_std + imagenet_mean) * 255, 0, 255)
    return output


def prep_img_batches(img_path, img2_paths, tgt2_paths, res, hres):

  image = Image.open(img_path).convert('RGB')#.filter(LUT)
  image = np.array(image.resize((res, hres))) / 255.

  image_batch, target_batch = [], []
  for img2_path, tgt2_path in zip(img2_paths, tgt2_paths):
      img2 = Image.open(img2_path).convert('RGB')#.filter(LUT)
      img2 = img2.resize((res, hres))
      img2 = np.array(img2) / 255.

      tgt2 = Image.open(tgt2_path).convert('RGB')
      tgt2 = tgt2.resize((res, hres), Image.NEAREST)
      tgt2 = np.array(tgt2) / 255.

      tgt = tgt2  # tgt is not available
      tgt = np.concatenate((tgt2, tgt), axis=0)
      img = np.concatenate((img2, image), axis=0)

      assert img.shape == (2*res, res, 3), f'{img.shape}'
      # normalize by ImageNet mean and std
      img = img - imagenet_mean
      img = img / imagenet_std

      assert tgt.shape == (2*res, res, 3), f'{img.shape}'
      # normalize by ImageNet mean and std
      tgt = tgt - imagenet_mean
      tgt = tgt / imagenet_std

      image_batch.append(img)
      target_batch.append(tgt)

  return image_batch, target_batch


def segment_2d_seed(model, device, img_path, img2_paths, tgt2_paths, out_path):
    res, hres = 448, 448
    size = Image.open(img_path).size

    # prepare image batches for few-shot
    image_batch, target_batch = prep_img_batches(img_path, img2_paths, tgt2_paths, res, hres)
    img = np.stack(image_batch, axis=0)
    tgt = np.stack(target_batch, axis=0)

    """### Run SegGPT on the image"""
    # make random mask reproducible (comment out to make it change)
    torch.manual_seed(2)
    output = run_one_image(img, tgt, model, device)
    output = F.interpolate(
        output[None, ...].permute(0, 3, 1, 2),
        size=[size[1], size[0]],
        mode='nearest',
    ).permute(0, 2, 3, 1)[0].numpy()

    # output = input_image * (0.6 * output / 255 + 0.4)
    output = output.astype(np.uint8)[:, :, ::-1]
    output = Image.fromarray(output).convert('L')

    # _, output = cv2.threshold(cv2.cvtColor(output.astype(np.uint8) * 255, cv2.COLOR_BGR2GRAY),127,255,cv2.THRESH_BINARY)
    output.save(os.path.join(out_path, img_path.split('/')[-1]))


def segment_3d_volume(model, device, slice_paths, prompt_image, prompt_target, num_frames, out_path):
    res, hres = 448, 448

    # generate mask for first slice
    # segment_2d_seed(model, device, slice_paths[0], prompt_image, prompt_target, out_path)

    # load first slice
    frame = Image.open(slice_paths[0])
    img2 = frame.convert('RGB')#.filter(LUT)
    img2 = img2.resize((res, hres))
    img2 = np.array(img2) / 255.

    tgt2_path = os.path.join(out_path, slice_paths[0].split('/')[-1])
    tgt2 = Image.open(tgt2_path).convert('RGB')
    tgt2 = tgt2.resize((res, hres), Image.NEAREST)
    tgt2 = np.array(tgt2) / 255.

    # load slices frame-by-frame
    frames_cache, target_cache = Cache(num_frames), Cache(num_frames)

    for i, path in enumerate(slice_paths[1:]):
        frame = Image.open(path)

        # only contextual conditioning
        # image_batch, target_batch = [], []

        # use few-shot examples + contextual conditioning
        print("updated")
        image_batch, target_batch = prep_img_batches(slice_paths[0], prompt_image, prompt_target, res=448, hres=448)

        image = frame.convert('RGB')#.filter(LUT)
        input_image = np.array(image)
        size = image.size
        image = np.array(image.resize((res, hres))) / 255.

        for prompt, target in zip([img2] + frames_cache, [tgt2] + target_cache):
            tgt = target  # tgt is not available
            tgt = np.concatenate((target, tgt), axis=0)
            img = np.concatenate((prompt, image), axis=0)

            assert img.shape == (2*res, res, 3), f'{img.shape}'
            # normalize by ImageNet mean and std
            img = img - imagenet_mean
            img = img / imagenet_std

            assert tgt.shape == (2*res, res, 3), f'{img.shape}'
            # normalize by ImageNet mean and std
            tgt = tgt - imagenet_mean
            tgt = tgt / imagenet_std

            image_batch.append(img)
            target_batch.append(tgt)

        img = np.stack(image_batch, axis=0)
        tgt = np.stack(target_batch, axis=0)

        # np.save(f'../output/img{i}.npy', img)
        # np.save(f'../output/tgt{i}.npy', tgt)

        torch.manual_seed(2)
        output = run_one_image(img, tgt, model, device)

        frames_cache.append(image)
        target_cache.append(
            output.mean(-1) \
                .gt(128).float() \
                .unsqueeze(-1).expand(-1, -1, 3) \
                .numpy()
        )

        output = F.interpolate(
            output[None, ...].permute(0, 3, 1, 2),
            size=[size[1], size[0]],
            mode='nearest',
        ).permute(0, 2, 3, 1)[0].numpy()

        # output = input_image * (0.6 * output / 255 + 0.4)
        output = output.astype(np.uint8)[:, :, ::-1]
        # _, output = cv2.threshold(cv2.cvtColor(output.astype(np.uint8) * 255, cv2.COLOR_BGR2GRAY),127,255,cv2.THRESH_BINARY)

        # output = Image.fromarray(output).convert('L')
        # output.save(os.path.join(out_path, path.split('/')[-1]))

        # save side-by-side image
        # output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
        output_image = np.hstack([input_image, output])
        cv2.imwrite(os.path.join(out_path, path.split('/')[-1]), output_image)


def prepare_model(chkpt_dir, arch='seggpt_vit_large_patch16_input896x448', seg_type='instance'):
    # build model
    model = getattr(models, arch)()
    model.seg_type = seg_type
    # load model
    checkpoint = torch.load(chkpt_dir, map_location='cpu')
    msg = model.load_state_dict(checkpoint['model'], strict=False)
    model.eval()
    return model
