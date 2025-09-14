

from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
from PIL import Image


config = Cfg.load_config_from_name('vgg_transformer')


config['weights'] = 'weights/transformerocr.pth' 

config['device'] = 'cpu'                
config['predictor']['beamsearch'] = False  
ocr_model = Predictor(config)


#image_path = "data_test/a8.png"
image_path = "outputs/crops/cars12_crop_0.jpg"   
img = Image.open(image_path)

pred_text = ocr_model.predict(img)
print("Kết quả OCR:", pred_text)

# deactivate