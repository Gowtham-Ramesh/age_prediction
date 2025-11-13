import tensorflow as tf
import numpy as np
import cv2
import logging
from ultralytics import YOLO
import sys
import os

def last_stage_model_inference(tflite_model_path, test_array):
    logging.info("Starting last stage model inference.")
    
    # Load the TFLite model
    logging.info(f"Loading TFLite model from {tflite_model_path}.")
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    logging.info("Model loaded and tensors allocated.")

    IMG_SIZE = (224, 224)
    # Prepare the input data (use test_img directly as input)
    logging.info("Preparing input data.")
    test_img = np.array(test_array, dtype=np.uint8)  # Convert input array to uint8
    if test_img is None:
        logging.error("Image not found. Please check the path to 'test.jpg'.")
        raise ValueError("Image not found. Please check the path to 'test.jpg'.")
    test_img_resized = cv2.resize(test_img, IMG_SIZE)  # Resize the image to match the model's input size
    test_img_array = test_img_resized.reshape((1, IMG_SIZE[0], IMG_SIZE[1], 3)).astype(np.float32)
    test_img_array = tf.keras.applications.mobilenet_v3.preprocess_input(test_img_array)  # Preprocess the image
    logging.info("Input data prepared.")

    # Set the input tensor
    logging.info("Setting input tensor.")
    interpreter.set_tensor(input_details[0]['index'], test_img_array)

    # Run inference
    logging.info("Running inference.")
    interpreter.invoke()

    # Get the output
    logging.info("Fetching output data.")
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predicted_age_tflite = output_data[0][0]
    logging.info(f"Inference completed. Predicted age: {predicted_age_tflite}")

    return predicted_age_tflite

def first_stage_model_inference(yolo_model_path, image_path):
    logging.info("Starting first stage model inference.")
    logging.info(f"Loading YOLO model from {yolo_model_path}.")
    model = YOLO(yolo_model_path)
    results = model.predict(source=image_path, save=True, imgsz=640)

    if results:
        logging.info("YOLO model inference completed. Processing results.")
        boxes = results[0].boxes

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            logging.info(f"Detected bounding box {i}: ({x1}, {y1}, {x2}, {y2}).")
            # Crop the image using the bounding box coordinates
            cropped_face = cv2.imread(image_path)[int(y1):int(y2), int(x1):int(x2)]
            logging.info("Cropped face from the image.")
            return cropped_face
    else:
        logging.warning("No results found during YOLO model inference.")

# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("Starting the inference pipeline.")
    if len(sys.argv) != 2:
        logging.error("Usage: python model_inference.py <image_path>")
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        logging.error(f"Image path does not exist: {image_path}")
        sys.exit(1)
    # Models
    yolo_model_path = "saved_models/prep_model.tflite"
    inference_model_path = "saved_models/model.tflite"
    try:
        face_crop = first_stage_model_inference(yolo_model_path, image_path)
        if face_crop is not None:
            p_age = last_stage_model_inference(inference_model_path, face_crop)
            logging.info(f"Predicted Age: {p_age}")
        else:
            logging.warning("No face detected. Skipping last stage inference.")
    except Exception as e:
        logging.error(f"An error occurred: {e}")
