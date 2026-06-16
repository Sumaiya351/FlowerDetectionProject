import os
import cv2

input_root = 'images'  # Root folder with flower category folders
output_root = 'resized_images'  # Output folder for resized images
target_size = (224, 224)

# Create output root directory if not exists
os.makedirs(output_root, exist_ok=True)

# Loop through each flower category folder
for flower_folder in os.listdir(input_root):
    input_folder_path = os.path.join(input_root, flower_folder)
    
    # Skip if not a folder
    if not os.path.isdir(input_folder_path):
        continue

    # Create corresponding output subfolder
    output_folder_path = os.path.join(output_root, flower_folder)
    os.makedirs(output_folder_path, exist_ok=True)

    # Loop through image files inside each flower folder
    for image_file in os.listdir(input_folder_path):
        if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            input_image_path = os.path.join(input_folder_path, image_file)
            output_image_path = os.path.join(output_folder_path, image_file)

            # Read the image
            image = cv2.imread(input_image_path)

            if image is not None:
                # Resize with stretching to 224x224
                resized_image = cv2.resize(image, target_size)

                # Save the resized image
                success = cv2.imwrite(output_image_path, resized_image)
                if success:
                    print(f"✅ Resized and saved: {output_image_path}")
                else:
                    print(f"❌ Failed to save: {output_image_path}")
            else:
                print(f"❌ Failed to read: {input_image_path}")
