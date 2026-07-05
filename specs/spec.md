# Image style transfer application

## Idea

Application for image style transfer from one image to the other. User can upload 2 images: content image and style image.
After configuration of parameters the apps performs style transfer. The result of style transfer presented in real time. The final image can be downloaded.

## UI

User can upload 2 images and set the type of the image: content or style.

Possible configuration parameters:

- pretrained model
- transfer epochs count
- weight of content
- weight of style

## Backend

Image style transfer works with torchvision pretrained models.
The model details are abstracted through generic interface.

## Logic
