from ultralytics import YOLO
import cv2


det_model = YOLO("weights/best.pt")  


#image_path = "data_test/test1.jpg"   
#results = det_model.predict(source=image_path, conf=0.5, save=True)  


#for r in results:
#    im_array = r.plot()  
#    cv2.imshow("YOLO Detection", im_array)
#    cv2.waitKey(0)
#    cv2.destroyAllWindows()