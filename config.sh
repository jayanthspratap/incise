git clone https://github.com/baaivision/Painter
cd Painter/SegGPT/SegGPT_inference && wget https://huggingface.co/BAAI/SegGPT/resolve/main/seggpt_vit_large.pth
pip install git+https://github.com/facebookresearch/detectron2.git
pip install fairscale==0.4.13
pip install --upgrade timm
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu118
