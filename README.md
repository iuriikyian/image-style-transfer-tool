# Image style transfer tool

Image transfer based on pretrained VGG19 PyTorch model. The user interface created with Streamlit. The images processing implemented as a background process with communication between UI and background through file system.

## Configuration

1. create conda environment with
   ```bash
   conda env create -f environment.yaml
   conda activate streamlit.env
   ```
2. run the application
   ```bash
   streamlit run app.py
   ```

## Development

| file                          | content                                                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| app.py                        | Streamlit UI                                                                             |
| processr.py                   | image style transfer background process entry point                                      |
| style_transfer/vgg19_model.py | style transfer logic, based on using pretrained torchvision VGG19 model                  |
| task_util.py                  | logic of saving/reading data, used for communication between UI and background processes |
| test_xxx.py                   | pytest unit-tests                                                                        |

### Testing

1. static MyPy tests
   ```bash
   mypy
   ```
2. pytest unit-tests
   ```bash
   pytest
   ```
