import os
import torch
from torch import optim
from PIL import Image
from torchvision import models, transforms

from task_utils import (
    load_task_data,
    load_task_status,
    save_task_status,
    find_image,
    ImageType,
    TaskData
)

def select_device():
    """return most powerful available CPU/GPU device"""
    device_id = "cpu"
    if torch.cuda.is_available():
        device_id = "cuda"
    elif torch.mps.is_available():
        device_id = "mps"
    return torch.device(device_id)    

def load_model():
    """Load mode feature extraction with freezing the layers"""
    vgg19_model = models.vgg19(pretrained=True)

    # extract features
    vgg_features = vgg19_model.features

    # freeze features
    for param in vgg_features.parameters():
        param.requires_grad_(False)
        
    return vgg_features

def get_features(image, model):
    """Extract styles and content layer from the image
    with feature extraction layers of the model
    
    Returns dictionary {layer_name: layer_content}
    """
    # layers to extract to use for style/content transfer
    # (from research paper) 
    layers = {'0': 'conv1_1',
              '5': 'conv2_1', 
              '10': 'conv3_1', 
              '19': 'conv4_1',
              '21': 'conv4_2',  # Content Extraction layer
              '28': 'conv5_1'}
        
    features = {}
    # process feature layers over the image
    # with extraction of specific layers info
    for name, layer in model._modules.items():
        image = layer(image)
        if name in layers:
            features[layers[name]] = image
            
    return features

def gram_matrix(tensor):
    """Gram matrix of the tensor
    (Allows to strip content information from the layer data)
    """
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

def load_image(img_path, max_size=400, shape=None):
    """load image and convert it in tensor"""
    image = Image.open(img_path).convert('RGB')
    if max(image.size) > max_size:
        size = max_size
    else:
        size = max(image.size)
    
    if shape is not None:
        size = shape
 
    in_transform = transforms.Compose([
                        transforms.Resize(size),
                        transforms.ToTensor(),
                        transforms.Normalize([0.5],[0.5])])
 
    image = in_transform(image).unsqueeze(0)
    return image

def create_target(content_image):
    """Create target image as a copy of content image"""
    target = content_image.clone().requires_grad_(True)
    return target.to(select_device())

def tensor_to_image(tensor):
    """Convert a normalized image tensor back into a PIL image."""
    image = tensor.clone().detach().cpu().squeeze(0)
    image = (image * 0.5 + 0.5).clamp(0, 1)
    return transforms.ToPILImage()(image)

def save_target_image(target, session_dir:str, epoch:int) -> str:
    """Save a snapshot of the target image for the given epoch under images/."""
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    image_name = f"target_{epoch}.png"
    image_path = os.path.join(images_dir, image_name)
    tensor_to_image(target).save(image_path)
    return os.path.join("images", image_name)

def create_style_gram_features(style_image, model):
    """extract style features"""
    style_features = get_features(style_image, model)

    # strip content from style features
    return {
        layer: gram_matrix(style_features[layer]) 
        for layer in style_features
    }

def run_style_transfer(model, session_dir:str, content_image, style_image, task_data:TaskData):
    """Run style transfer between images"""
    content_features =  get_features(content_image, model)
    style_gram_features = create_style_gram_features(style_image, model)
    
    target = create_target(content_image).to(select_device())
    
    # set different weights for different layers of style
    style_weights = {'conv1_1': 1.,
                    'conv2_1': 0.75,
                    'conv3_1': 0.2,
                    'conv4_1': 0.2,
                    'conv5_1': 0.2}
    optimizer = optim.Adam([target], lr=0.003)

    records = []
    for epoch in range(task_data.epochs):
        for i in range(task_data.epoch_size):
            # extract features of the target
            target_features = get_features(target, model)

            # compare content difference
            content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2'])**2)
            
            # compare styles difference
            style_loss = torch.tensor(0).type(torch.float32).to(select_device())
            for layer in style_weights:
                target_feature = target_features[layer]
                # strip content from style
                target_gram = gram_matrix(target_feature)
                # style of the layer
                style_gram = style_gram_features[layer]
                layer_style_loss = style_weights[layer] * torch.mean((target_gram - style_gram)**2)
                _, d, h, w = target_feature.shape
                style_loss += layer_style_loss / (d * h * w)
            
            # total difference
            total_loss = task_data.content_weight * content_loss + task_data.style_weight * style_loss
            
            # optimization of the target to match style and content
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        target_image_path = save_target_image(target, session_dir, epoch)
        records.append(dict(
            epoch = epoch,
            loss = total_loss.clone().detach().cpu().tolist(),
            content_loss=content_loss.clone().detach().cpu().tolist(),
            style_loss=style_loss.clone().detach().cpu().tolist(),
            target_image=target_image_path
        ))
        status = load_task_status(session_dir)
        status["metrics"] = records
        status["progress"] = f"{epoch} / {task_data.epochs}"
        print(records)
        save_task_status(session_dir, status)
      

def process(session_dir, session_id):
    """Perform style transfer processing"""
    def save_state(state_str, progress = None):
        try:
            state = load_task_status(session_dir)
        except FileNotFoundError:
            state = dict(
                session_id=session_id,
                metrics=[]
            )
        state["state"] = state_str
        if process is not None:
            state["progress"] = progress
        save_task_status(session_dir, state)

    task_data = load_task_data(session_dir)
    save_state("loading-model", 0)
    device = select_device()
    model = load_model().to(device)

    save_state("loading-images")
    content_img_path = find_image(session_dir, ImageType.CONTENT_IMG)
    style_img_path = find_image(session_dir, ImageType.STYLE_IMG)
    content_image = load_image(content_img_path).to(device)
    style_image = load_image(style_img_path).to(device)
    
    save_state("running-style-transfer")
    run_style_transfer(model, session_dir, content_image, style_image, task_data)
    save_state("finished")