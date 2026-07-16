# src/data_loader.py

import tensorflow as tf

def load_image_datasets(
    data_dir,
    image_size,
    batch_size=32,
    validation_split=0.2,
    seed=42,
):
    """
    Loads training and validation image datasets.

    Args:
        data_dir (str): Path to dataset directory.
        image_size (tuple): Size to resize images.
        batch_size (int): Number of images per batch.
        validation_split (float): Fraction of data for validation.
        seed (int): Random seed for reproducibility.

    Returns:
        train_ds, val_ds, class_names
    """

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="int",
    )

    class_names = train_ds.class_names

    return train_ds, val_ds, class_names