import torch
import torchvision.transforms.functional as FT


imagenet_mean = [0.485, 0.456, 0.406] 
imagenet_std = [0.229, 0.224, 0.225]    


def pil_to_normalized_tensor(pil_img):
    """
    PIL image -> ImageNet-normalized tensor, ready as model input.
    Used for SRCNN, FSRCNN, VDSR.

    Step 1: PIL -> tensor [0, 1]
    Step 2: tensor [0, 1] -> normalized tensor using mean/std
    """
    tensor_01 = FT.to_tensor(pil_img)

    mean_tensor = torch.FloatTensor(imagenet_mean).unsqueeze(1).unsqueeze(2)
    std_tensor = torch.FloatTensor(imagenet_std).unsqueeze(1).unsqueeze(2)

    normalized = (tensor_01 - mean_tensor) / std_tensor  
    return normalized


def normalized_tensor_to_pil(tensor_img):
    """
    ImageNet-normalized tensor -> PIL image, for viewing.

    Step 1: normalized tensor -> tensor [0, 1]   (inverse of the above)
    Step 2: tensor [0, 1] -> PIL image
    """
    mean_tensor = torch.FloatTensor(imagenet_mean).unsqueeze(1).unsqueeze(2).to(tensor_img.device)
    std_tensor = torch.FloatTensor(imagenet_std).unsqueeze(1).unsqueeze(2).to(tensor_img.device)

    tensor_01 = std_tensor * tensor_img + mean_tensor
    tensor_01 = torch.clamp(tensor_01, 0., 1.) 
    return FT.to_pil_image(tensor_01)


def pil_to_neg1_1_tensor(pil_img):
    """
    PIL image -> tensor in range [-1, 1], ready as input/target for SRResNet
    (which has a tanh output activation, so it produces values in [-1, 1]).

    Step 1: PIL -> tensor [0, 1]
    Step 2: tensor [0, 1] -> tensor [-1, 1]   via y = 2x - 1
    """
    tensor_01 = FT.to_tensor(pil_img)
    tensor_neg1_1 = 2. * tensor_01 - 1.
    return tensor_neg1_1


def neg1_1_tensor_to_pil(tensor_img):
    """
    Tensor in range [-1, 1] (e.g. SRResNet output) -> PIL image, for viewing.

    Step 1: tensor [-1, 1] -> tensor [0, 1]   via x = (y + 1) / 2   (inverse of the above)
    Step 2: tensor [0, 1] -> PIL image
    """
    tensor_01 = (tensor_img + 1.) / 2.
    tensor_01 = torch.clamp(tensor_01, 0., 1.)  
    return FT.to_pil_image(tensor_01)