from email.mime import image
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import os
import pandas as pd

dataset_path = 'Project Data'
train_folder = f'{dataset_path}/Train'
val_folder = f'{dataset_path}/Val'


print("Train Folder Contents:", os.listdir(train_folder))
print("Validation Folder Contents:", os.listdir(val_folder))

train_images_folder = os.path.join(train_folder, "images")

def display_sample_images(images_folder, num_classes=5):
    classes = os.listdir(images_folder)[:num_classes]  # Select first `num_classes` classes
    fig, ax = plt.subplots(1, num_classes, figsize=(15, 5))

    for i, class_name in enumerate(classes):
        class_path = os.path.join(images_folder, class_name)
        sample_image = os.listdir(class_path)[0]  # Get first image in the class folder
        img_path = os.path.join(class_path, sample_image)
        img = Image.open(img_path)
        ax[i].imshow(img)
        ax[i].set_title(class_name)
        ax[i].axis('off')
    plt.show()

display_sample_images(train_images_folder)

# Function to count images in each subfolder
def count_images_in_subfolders(images_folder):
    class_counts = {class_name: len(os.listdir(os.path.join(images_folder, class_name))) for class_name in os.listdir(images_folder)}
    return pd.DataFrame(list(class_counts.items()), columns=['Class', 'Image Count'])

# Analyze Train images
train_distribution = count_images_in_subfolders(train_images_folder)
print("\nTrain Distribution:")
print(train_distribution)

# Analyze Validation images
val_images_folder = os.path.join(val_folder, "images")
val_distribution = count_images_in_subfolders(val_images_folder)
print("\nValidation Distribution:")
print(val_distribution)

# Mapping sub-classes to main plant types
plant_mapping = {
    'Apple': ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy'],
    'Cherry': ['Cherry_(including_sour)___healthy', 'Cherry_(including_sour)___Powdery_mildew'],
    'Corn': ['Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
             'Corn_(maize)___Common_rust_',
             'Corn_(maize)___healthy',
             'Corn_(maize)___Northern_Leaf_Blight'],
    'Grape': ['Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
              'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)'],
    'Peach': ['Peach___Bacterial_spot', 'Peach___healthy'],
    'Pepper': ['Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy'],
    'Potato': ['Potato___Early_blight', 'Potato___healthy', 'Potato___Late_blight'],
    'Strawberry': ['Strawberry___healthy', 'Strawberry___Leaf_scorch'],
    'Tomato': ['Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy',
               'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
               'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
               'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus']
}

# Reverse mapping for later use
subclass_to_plant = {subclass: plant for plant, subclasses in plant_mapping.items() for subclass in subclasses}
print(subclass_to_plant)

import os
import shutil
from tensorflow.keras.preprocessing.image import ImageDataGenerator


train_dir = 'Project Data/Train'  # المسار إلى مجلد التدريب
val_dir = 'Project Data/Val'  # المسار إلى مجلد التحقق

# إنشاء مجلدات جديدة لأنواع النباتات
def prepare_folders(base_dir, plant_mapping):
    # التأكد من أن المجلدات فارغة
    for plant in plant_mapping.keys():
        plant_folder = os.path.join(base_dir, plant)
        if not os.path.exists(plant_folder):
            os.makedirs(plant_folder)

# إعادة تسمية الفئات الفرعية إلى الأنواع الرئيسية في المجلدات الخاصة بالتدريب والتحقق
def rename_subclasses_to_main_class(base_dir, subclass_to_plant):
    for subfolder in os.listdir(base_dir):
        subfolder_path = os.path.join(base_dir, subfolder)
        if os.path.isdir(subfolder_path):
            main_class = subclass_to_plant.get(subfolder)  # الحصول على النوع الرئيسي
            if main_class:
                # إنشاء مجلد للنوع الرئيسي إن لم يكن موجود
                main_class_folder = os.path.join(base_dir, main_class)
                if not os.path.exists(main_class_folder):
                    os.makedirs(main_class_folder)
                # نقل الصور إلى المجلد الرئيسي
                for file in os.listdir(subfolder_path):
                    shutil.move(os.path.join(subfolder_path, file), os.path.join(main_class_folder, file))
                # حذف المجلد الفرعي القديم بعد النقل
                shutil.rmtree(subfolder_path)

# تجهيز المجلدات
prepare_folders(train_dir, plant_mapping)
prepare_folders(val_dir, plant_mapping)

# إعادة تسمية الفئات الفرعية إلى الأنواع الرئيسية في مجلدات التدريب والتحقق
rename_subclasses_to_main_class(train_dir, subclass_to_plant)
rename_subclasses_to_main_class(val_dir, subclass_to_plant)

# التأكد من أن البيانات تم تحضيرها بشكل صحيح
print("Train directory contents:", os.listdir(train_dir))
print("Validation directory contents:", os.listdir(val_dir))

# إعداد ImageDataGenerator للتدريب والتحقق
train_datagen = ImageDataGenerator(rescale=1./255)  # Normalize the images
val_datagen = ImageDataGenerator(rescale=1./255)  # Normalize the images

# تحميل بيانات التدريب
train_generator = train_datagen.flow_from_directory(
    train_dir,  # المسار إلى مجلد التدريب بعد التعديل
    target_size=(150, 150),  # تغيير الحجم للصورة
    batch_size=32,
    class_mode='categorical'  # تصنيف متعدد الفئات
)

# تحميل بيانات التحقق
validation_generator = val_datagen.flow_from_directory(
    val_dir,  # المسار إلى مجلد التحقق بعد التعديل
    target_size=(150, 150),  # تغيير الحجم للصورة
    batch_size=32,
    class_mode='categorical'  # تصنيف متعدد الفئات
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

model = Sequential()

# الطبقة الأولى: Conv2D + MaxPooling2D
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))

# الطبقة الثانية: Conv2D + MaxPooling2D
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# الطبقة الثالثة: Conv2D + MaxPooling2D
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# تحويل البيانات من 2D إلى 1D باستخدام Flatten
model.add(Flatten())

# الطبقة الكثيفة: Dense
model.add(Dense(128, activation='relu'))

# طبقة الإخراج: Dense مع 9 فئات (النباتات فقط)
model.add(Dense(9, activation='softmax'))  # 9 فئات للتصنيف

# تجميع النموذج
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])

# طباعة ملخص النموذج
model.summary()

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=10,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)

model.save('plant_disease_classifier_model.h5')  # حفظ النموذج بصيغة HDF5

import matplotlib.pyplot as plt

def plot_training_history(history):
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

plot_training_history(history)

val_loss, val_accuracy = model.evaluate(validation_generator)
print(f'Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}')

from tensorflow.keras.models import load_model

model = load_model('/content/plant_disease_classifier_model.h5')

img_path = '/content/6f75cbf6-25c5-4b56-911d-c8a6ffa242d4___RS_Early.B 7914.JPG'  # استبدل هذا بالمسار الفعلي للصورة

img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

img_array /= 255.0

predictions = model.predict(img_array)

predicted_class_index = np.argmax(predictions, axis=1)

class_labels = train_generator.class_indices
class_labels = {v: k for k, v in class_labels.items()}

predicted_class_name = class_labels[predicted_class_index[0]]

print(f"Predicted Class: {predicted_class_name}")