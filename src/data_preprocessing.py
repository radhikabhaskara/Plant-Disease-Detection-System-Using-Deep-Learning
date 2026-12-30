import os
import sys
import shutil
import glob
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# pyrefly: ignore [missing-import]
import numpy as np
import tensorflow as tf
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src import config
from src.utils import is_valid_image

def scan_dataset(raw_dir):
    raw_path = Path(raw_dir)
    stats = {'total': 0, 'classes': {}}
    for class_dir in raw_path.iterdir():
        if class_dir.is_dir():
            images = list(class_dir.glob('*'))
            valid_images = [img for img in images if is_valid_image(img)]
            count = len(valid_images)
            stats['classes'][class_dir.name] = count
            stats['total'] += count
    return stats

def clean_dataset(raw_dir):
    raw_path = Path(raw_dir)
    removed_count = 0
    for class_dir in raw_path.iterdir():
        if class_dir.is_dir():
            for img_path in class_dir.glob('*'):
                if not is_valid_image(img_path):
                    img_path.unlink()
                    removed_count += 1
    return removed_count

def create_data_splits(raw_dir, processed_dir, test_split=config.TEST_SPLIT, val_split=config.VAL_SPLIT, seed=config.RANDOM_SEED):
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    
    # Clean processed dir if it exists
    if processed_path.exists():
        shutil.rmtree(processed_path)
        
    for split in ['train', 'val', 'test']:
        for class_name in config.CLASS_NAMES:
            (processed_path / split / class_name).mkdir(parents=True, exist_ok=True)
            
    for class_name in config.CLASS_NAMES:
        class_dir = raw_path / class_name
        if not class_dir.exists():
            continue
            
        images = [str(p) for p in class_dir.glob('*') if is_valid_image(p)]
        if not images:
            continue
            
        # First split into train_val and test
        train_val_imgs, test_imgs = train_test_split(images, test_size=test_split, random_state=seed)
        
        # Then split train_val into train and val
        # Adjust val_split to represent proportion of train_val
        val_proportion = val_split / (1.0 - test_split)
        train_imgs, val_imgs = train_test_split(train_val_imgs, test_size=val_proportion, random_state=seed)
        
        splits = {
            'train': train_imgs,
            'val': val_imgs,
            'test': test_imgs
        }
        
        for split_name, imgs in splits.items():
            for img_path in imgs:
                src = Path(img_path)
                dst = processed_path / split_name / class_name / src.name
                shutil.copy2(src, dst)

def get_data_generators(processed_dir, img_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE):
    processed_path = Path(processed_dir)
    
    train_datagen = ImageDataGenerator(**config.AUGMENTATION_CONFIG)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        processed_path / 'train',
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        seed=config.RANDOM_SEED
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        processed_path / 'val',
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        seed=config.RANDOM_SEED,
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        processed_path / 'test',
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        seed=config.RANDOM_SEED,
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

def get_tf_datasets(processed_dir, img_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE):
    processed_path = Path(processed_dir)
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        processed_path / 'train',
        label_mode='categorical',
        image_size=img_size,
        batch_size=batch_size,
        seed=config.RANDOM_SEED
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        processed_path / 'val',
        label_mode='categorical',
        image_size=img_size,
        batch_size=batch_size,
        seed=config.RANDOM_SEED,
        shuffle=False
    )
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        processed_path / 'test',
        label_mode='categorical',
        image_size=img_size,
        batch_size=batch_size,
        seed=config.RANDOM_SEED,
        shuffle=False
    )
    
    # Augmentation pipeline for training dataset
    augmentation_layers = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
    ], name="tf_data_augmentation")

    autotune = tf.data.AUTOTUNE
    train_ds = (
        train_ds
        .map(lambda x, y: (augmentation_layers(x / 255.0, training=True), y), num_parallel_calls=autotune)
        .prefetch(buffer_size=autotune)
    )
    val_ds = (
        val_ds
        .map(lambda x, y: (x / 255.0, y), num_parallel_calls=autotune)
        .prefetch(buffer_size=autotune)
    )
    test_ds = (
        test_ds
        .map(lambda x, y: (x / 255.0, y), num_parallel_calls=autotune)
        .prefetch(buffer_size=autotune)
    )
    
    return train_ds, val_ds, test_ds

def visualize_samples(generator, num_images=8, save_path=None):
    x, y = next(generator)
    class_indices = {v: k for k, v in generator.class_indices.items()}
    
    plt.figure(figsize=(15, 10))
    for i in range(min(num_images, len(x))):
        plt.subplot(2, 4, i+1)
        plt.imshow(x[i])
        class_name = class_indices[np.argmax(y[i])]
        # Simplify class name for display
        display_name = class_name.replace('Tomato___', '')
        plt.title(display_name)
        plt.axis('off')
        
    if save_path:
        plt.savefig(save_path)
    plt.close()

def visualize_augmentation(image_path, save_path=None):
    img = tf.keras.utils.load_img(image_path, target_size=config.IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    
    datagen = ImageDataGenerator(**config.AUGMENTATION_CONFIG)
    
    plt.figure(figsize=(15, 10))
    # Original
    plt.subplot(2, 4, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis('off')
    
    # Augmented
    i = 2
    for batch in datagen.flow(x, batch_size=1):
        plt.subplot(2, 4, i)
        plt.imshow(batch[0])
        plt.title(f"Augmented {i-1}")
        plt.axis('off')
        i += 1
        if i > 8:
            break
            
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_class_distribution(class_counts, save_path=None):
    classes = [c.replace('Tomato___', '') for c in class_counts.keys()]
    counts = list(class_counts.values())
    
    plt.figure(figsize=(15, 8))
    plt.bar(classes, counts)
    plt.xticks(rotation=45, ha='right')
    plt.title('Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Number of Images')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def get_dataset_stats():
    processed_path = Path(config.DATA_PROCESSED_DIR)
    stats = {}
    total_images = 0
    
    for split in ['train', 'val', 'test']:
        split_path = processed_path / split
        if not split_path.exists():
            continue
            
        split_count = 0
        stats[split] = {}
        for class_dir in split_path.iterdir():
            if class_dir.is_dir():
                count = len(list(class_dir.glob('*')))
                stats[split][class_dir.name] = count
                split_count += count
        
        stats[f'{split}_total'] = split_count
        total_images += split_count
        
    stats['total_images'] = total_images
    return stats


if __name__ == '__main__':
    print("=== Plant Disease Dataset Status ===")
    stats = get_dataset_stats()
    if stats.get('total_images', 0) > 0:
        print(f"Total processed images: {stats.get('total_images')}")
        for s in ['train', 'val', 'test']:
            print(f"  {s.upper()}: {stats.get(f'{s}_total', 0)} images")
    else:
        print("No processed images found in data/processed/.")

