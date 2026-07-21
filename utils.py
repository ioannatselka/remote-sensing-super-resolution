import torch
import torchvision.transforms.functional as FT


imagenet_mean = [0.485, 0.456, 0.406] 
imagenet_std = [0.229, 0.224, 0.225]    


def pil_to_normalized_tensor(pil_img):
    
    tensor_01 = FT.to_tensor(pil_img)

    mean_tensor = torch.FloatTensor(imagenet_mean).unsqueeze(1).unsqueeze(2)
    std_tensor = torch.FloatTensor(imagenet_std).unsqueeze(1).unsqueeze(2)

    normalized = (tensor_01 - mean_tensor) / std_tensor  
    return normalized


def normalized_tensor_to_pil(tensor_img):

    mean_tensor = torch.FloatTensor(imagenet_mean).unsqueeze(1).unsqueeze(2).to(tensor_img.device)
    std_tensor = torch.FloatTensor(imagenet_std).unsqueeze(1).unsqueeze(2).to(tensor_img.device)

    tensor_01 = std_tensor * tensor_img + mean_tensor
    tensor_01 = torch.clamp(tensor_01, 0., 1.) 
    return FT.to_pil_image(tensor_01)


def pil_to_neg1_1_tensor(pil_img):

    tensor_01 = FT.to_tensor(pil_img)
    tensor_neg1_1 = 2. * tensor_01 - 1.
    return tensor_neg1_1


def neg1_1_tensor_to_pil(tensor_img):

    tensor_01 = (tensor_img + 1.) / 2.
    tensor_01 = torch.clamp(tensor_01, 0., 1.)  
    return FT.to_pil_image(tensor_01)
